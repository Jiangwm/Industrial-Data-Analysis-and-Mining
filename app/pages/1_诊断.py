"""诊断页：选择测试轴承，按时间顺序回放快照，查看异常分数曲线与最新诊断报告，并向诊断智能体提问。

诊断服务用 st.cache_resource 缓存（各会话共用，快照只读取一次）；诊断智能体与对话历史按会话保存。
换轴承、或回放退回到对话中某个问题之前的快照时，清空对话历史并重置智能体，已显示的回答不会引用之后的快照。
没有大模型 key 时，回放、曲线和诊断报告（文字由模板生成）照常可用，对话区给出提示并禁用。
"""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # 从任意目录启动时也能导入 idam
    sys.path.insert(0, str(ROOT))

import streamlit as st

from idam.agents.diagnosis_agent import SUGGESTED_QUESTIONS, AgentTurn, DiagnosisAgent
from idam.agents.diagnosis_payload import STATUS_SHORT_ZH, STATUS_ZH, status_of
from idam.agents.diagnosis_report import build_report_document, generate_report, render_report_markdown
from idam.agents.diagnosis_tools import DiagnosisToolkit, ReplayContext
from idam.agents.diagnosis_ui import anomaly_curve_figure
from idam.bearing.diagnosis import RISK_LEVEL_ZH, DiagnosisService
from idam.bearing.diagnosis.service import DEFAULT_CONFIG
from idam.bearing.metadata import get_bearing
from idam.bearing.splits import get_split_scheme
from idam.config import load_config
from idam.llm import LLMConfigError, create_chat_model, load_llm_settings, missing_key_message

SERVICE_ERRORS = (FileNotFoundError, KeyError, ValueError)
SERVICE_HINT = (
    "诊断服务需要 results/ 中的健康基线、异常检测模型、svm 分类器与 random_forest 剩余寿命模型，"
    "请先按 README 依次运行 fit_preprocessor、train_classifier、train_rul 与 python -m idam.bearing.diagnosis fit。"
)
NO_KEY_MESSAGE = missing_key_message(
    "回放、异常分数曲线和诊断报告的数据部分照常显示，报告文字由模板生成，对话区不可用。", restart=True,
)
FINDINGS_HINT = "自动核对发现下列内容在本轮工具结果和当前诊断报告中找不到来源，或与诊断服务的结论矛盾，请以诊断报告为准："

st.set_page_config(page_title="诊断智能体", page_icon="🛠️", layout="wide")


@st.cache_resource(show_spinner="正在加载诊断服务……")
def get_service() -> DiagnosisService:
    return DiagnosisService.from_config(DEFAULT_CONFIG)


@st.cache_resource(show_spinner=False)
def get_llm():
    return create_chat_model()


@st.cache_data(show_spinner=False)
def get_split() -> tuple[str, list[str]]:
    scheme = get_split_scheme(load_config(DEFAULT_CONFIG)["split"])
    return scheme.name, list(scheme.test_bearings)


state = st.session_state
state.setdefault("diag_k", 1)
state.setdefault("diag_step", 1)
state.setdefault("diag_interval", 1.0)
state.setdefault("diag_turns", [])
state.setdefault("diag_reports", {})
if state.pop("diag_finished", False):  # 自动播放到最后一个快照后停止
    state.diag_playing = False


def lifetime_of(bearing_id: str) -> int:
    return get_bearing(bearing_id).lifetime_min


def clear_chat() -> None:
    """清空对话历史，并把智能体的对话与回放状态重置为当前回放位置。"""
    state.diag_turns = []
    if "diag_agent" in state:
        state.diag_agent.reset(state.diag_bearing, state.diag_k)


def chat_is_stale(bearing_id: str, k: int) -> bool:
    """对话中是否有其他轴承、或比第 k 个快照更晚的快照上的问答（换了轴承或回放后退）。"""
    return any(t.bearing_id != bearing_id or t.snapshot_index > k for t in state.diag_turns)


def rewind() -> None:
    """回到第 1 个快照并停止播放（换轴承、点“重置”时），同时清空对话。"""
    state.diag_k = 1
    state.diag_playing = False
    clear_chat()


def move(delta: int) -> None:
    state.diag_k = min(max(state.diag_k + delta, 1), lifetime_of(state.diag_bearing))


# ---------- 侧边栏：轴承与回放设置 ----------

split, bearings = get_split()
with st.sidebar:
    st.header("回放设置")
    bearing = st.selectbox("测试轴承", bearings, key="diag_bearing", on_change=rewind,
                           help=f"划分方案 {split} 的测试轴承；切换时清空对话")
    lifetime = lifetime_of(bearing)
    st.number_input("每步快照数", min_value=1, max_value=20, key="diag_step")
    st.toggle("自动播放", key="diag_playing")
    st.select_slider("播放间隔（秒）", options=[0.5, 1.0, 2.0, 3.0], key="diag_interval")
    st.caption("每个快照对应 1 分钟的振动数据；回放模拟实时读取，智能体只能看到已回放的快照。回放退回到提问时的快照之前会清空对话。")

service = get_service()
st.title("诊断智能体")
st.caption(
    f"按时间顺序回放测试轴承的快照：Isolation Forest 逐个判断快照是否异常，连续 {service.settings.n_consecutive} 个"
    "异常快照后触发失效部位与剩余寿命预测。诊断报告中的数字与类别字段由代码从诊断服务填入，大模型只撰写文字；"
    "对话回答经代码核对，发现没有来源的数字或矛盾的结论时在回答下方提示。"
)

try:
    llm_settings = load_llm_settings()
    llm_ready = llm_settings.has_api_key
except LLMConfigError as e:
    st.error(str(e))
    llm_ready = False
else:
    if not llm_ready:
        st.info(NO_KEY_MESSAGE)

state.diag_k = min(state.diag_k, lifetime)


# ---------- 回放、异常分数曲线与诊断报告 ----------


@st.fragment(run_every=state.diag_interval if state.get("diag_playing") else None)
def replay_panel() -> None:
    bearing_id = state.diag_bearing
    total = lifetime_of(bearing_id)
    if state.get("diag_playing"):
        if state.diag_k >= total:
            state.diag_finished = True
            st.rerun()
        state.diag_k = min(state.diag_k + state.diag_step, total)

    cols = st.columns([1, 1, 1, 7], vertical_alignment="bottom")
    cols[0].button("上一步", key="diag_prev", on_click=move, args=(-state.diag_step,), width="stretch")
    cols[1].button("下一步", key="diag_next", on_click=move, args=(state.diag_step,), width="stretch")
    cols[2].button("重置", key="diag_reset", on_click=rewind, width="stretch")
    cols[3].slider("快照序号", min_value=1, max_value=total, key="diag_k")
    k = state.diag_k
    if chat_is_stale(bearing_id, k):  # 上一步、拖动滑块退回到提问时的快照之前
        clear_chat()
        st.rerun()  # 重绘整页，去掉已显示的对话
    st.progress(k / total, text=f"回放进度：{bearing_id} 第 {k} / {total} 个快照（寿命进度 {k / total:.1%}）")

    try:
        with st.spinner(f"正在读取 {bearing_id} 的快照……"):
            report = service.diagnose(bearing_id, k)
            curve = service.anomaly_curve(bearing_id, k)
    except SERVICE_ERRORS as e:
        st.error(f"诊断服务出错：{e}\n\n{SERVICE_HINT}")
        return

    metrics = st.columns(4)
    metrics[0].metric("状态", STATUS_SHORT_ZH[status_of(report)], help=STATUS_ZH[status_of(report)])
    metrics[1].metric("异常分数", f"{report.anomaly_score:.4f}", help=f"阈值 {report.anomaly_threshold:.4f}，大于阈值判为异常")
    metrics[2].metric("连续异常快照", report.consecutive_anomalies, help=f"连续 {service.settings.n_consecutive} 个时触发预测")
    metrics[3].metric("风险等级", RISK_LEVEL_ZH[report.risk_level])

    left, right = st.columns([3, 2])
    with left:
        st.subheader("异常分数曲线")
        st.plotly_chart(anomaly_curve_figure(curve, total), key="diag_curve")
    with right:
        st.subheader("最新诊断报告")
        doc = state.diag_reports.get((bearing_id, k))
        if st.button("用大模型撰写报告文字", key="diag_report_llm", disabled=not llm_ready,
                     help="数字与类别字段始终取自诊断服务；大模型只撰写结论、判断依据与处置建议"):
            try:
                llm = get_llm()
            except LLMConfigError as e:
                st.error(str(e))
            else:
                with st.spinner("大模型正在撰写诊断报告……"):
                    doc = generate_report(report, llm, service.settings)
                state.diag_reports[(bearing_id, k)] = doc
        if doc is None:
            note = "文字由模板生成，点击上方按钮可由大模型撰写" if llm_ready else "未配置大模型，文字部分由模板生成"
            doc = build_report_document(report, None, service.settings, note)
        with st.container(height=520):
            st.markdown(render_report_markdown(doc))
        with st.expander("诊断报告 JSON（固定字段）"):
            st.json(doc.to_dict(), expanded=False)  # 不含 corrections（被拒绝的大模型输出）


replay_panel()


# ---------- 对话 ----------


def show_turn(turn: AgentTurn) -> None:
    with st.chat_message("user"):
        st.markdown(turn.question)
        st.caption(f"提问时的回放状态：{turn.bearing_id} 第 {turn.snapshot_index} 个快照")
    with st.chat_message("assistant"):
        st.markdown(turn.answer or "（没有回答）")
        if turn.findings:
            st.warning(FINDINGS_HINT + "\n\n" + "\n".join(f"- {f.describe()}" for f in turn.findings))
        if turn.tool_calls:
            with st.expander(f"工具调用 {len(turn.tool_calls)} 次：{'、'.join(turn.tool_names)}"):
                for call in turn.tool_calls:
                    st.markdown(f"`{call.name}({json.dumps(call.args, ensure_ascii=False)})`")
                    st.json(call.output, expanded=False)
        else:
            st.caption("本轮没有调用工具")


def get_agent() -> DiagnosisAgent:
    if "diag_agent" not in state:
        toolkit = DiagnosisToolkit(service, ReplayContext(state.diag_bearing, state.diag_k), bearings, split)
        state.diag_agent = DiagnosisAgent(toolkit, get_llm())
    return state.diag_agent


st.divider()
head, clear = st.columns([6, 1], vertical_alignment="bottom")
head.subheader("对话")
clear.button("清空对话", key="diag_clear", on_click=clear_chat, disabled=not state.diag_turns, width="stretch")
if not llm_ready:
    st.caption("对话需要大模型 API key（见页面顶部的提示）。")

for past in state.diag_turns:
    show_turn(past)

suggested = None
for col, question in zip(st.columns(len(SUGGESTED_QUESTIONS)), SUGGESTED_QUESTIONS):
    if col.button(question, key=f"diag_suggest_{question}", disabled=not llm_ready, width="stretch"):
        suggested = question
typed = st.chat_input("向诊断智能体提问，如：这个轴承还能用多久？", key="diag_chat", disabled=not llm_ready)
question = typed or suggested
if question and llm_ready:
    try:
        agent = get_agent()
    except LLMConfigError as e:
        st.error(str(e))
    else:
        agent.context.bearing_id, agent.context.snapshot_index = state.diag_bearing, state.diag_k
        try:
            with st.spinner("诊断智能体正在调用工具……"):
                turn = agent.ask(question)
        except Exception as e:  # noqa: BLE001 只显示异常类型：异常信息可能含接口返回的内容
            st.error(f"大模型调用失败（{type(e).__name__}），请检查网络与 .env 配置后重试。")
        else:
            state.diag_turns.append(turn)
            show_turn(turn)
