"""质检页：逐批处理模拟产线的图片，查看机台缺陷看板、机台趋势与最新缺陷预警，并向质检智能体提问。

YOLO 检测器、工艺文件索引（含 embedding 模型）与质检服务用 st.cache_resource 缓存，各会话共用；质检智能体与对话历史
按会话保存。页面用自己的数据库 results/neu/quality/app.db（与命令行的 quality.db 分开），可在页面上清空。
- 没有大模型 key：处理、看板与缺陷预警照常可用，对话区给出提示并禁用；
- 没有工艺文件索引：缺陷预警不附带关联工艺原因摘要，对话中的工艺文件检索返回错误说明；
- 没有 embedding 模型：缺陷预警的摘要照常（按元数据取工艺文件，不需要模型），对话中的工艺文件检索不可用；
- 没有 YOLO 权重：看板显示已有数据，处理按钮禁用。
YOLO 有 GPU 时在 GPU 上推理，否则用 CPU。
"""

import json
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # 从任意目录启动时也能导入 idam
    sys.path.insert(0, str(ROOT))

import streamlit as st

from idam.agents.quality_agent import SUGGESTED_QUESTIONS, QualityAgent, QualityTurn
from idam.agents.quality_tools import QualityToolkit
from idam.agents.quality_ui import machine_defect_figure, trend_figure, warning_rows
from idam.config import load_config, project_relative
from idam.llm import LLMConfigError, create_chat_model, load_llm_settings, missing_key_message
from idam.neu.quality import QualityService, QualitySettings
from idam.neu.quality import cli as quality_cli
from idam.neu.quality.service import DEFAULT_CONFIG
from idam.neu.rag import EmbeddingUnavailable, ProcessDocIndex

APP_DB = "results/neu/quality/app.db"
NO_KEY_MESSAGE = missing_key_message("处理图片、机台缺陷看板和缺陷预警列表照常可用，对话区不可用。", restart=True)
FINDINGS_HINT = "自动核对发现下列内容在本轮工具结果中找不到来源，或与只读规则、工艺文件的引用不符，请以看板与工具结果为准："
RAG_HINT = "请先运行 python -m idam.neu.rag build（第一次运行会下载 embedding 模型），然后重启应用。"

st.set_page_config(page_title="质检智能体", page_icon="🔍", layout="wide")


class UnavailableDetector:
    """检测器加载失败时的占位：调用时报错（页面同时禁用处理按钮）。"""

    def __init__(self, reason: str):
        self.reason = reason

    def detect(self, image):
        raise FileNotFoundError(self.reason)


@st.cache_data(show_spinner=False)
def get_config() -> dict:
    return load_config(DEFAULT_CONFIG)


@st.cache_resource(show_spinner="正在加载 YOLO 检测器……")
def get_detector():
    """(检测器, 出错说明, 设备)；有 GPU 时用 GPU。"""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        return quality_cli.yolo_detector(get_config(), device), None, device
    except (FileNotFoundError, ValueError) as e:
        return UnavailableDetector(str(e)), str(e), device


@st.cache_resource(show_spinner="正在打开工艺文件索引……")
def get_index():
    """(工艺文件索引, 索引的问题, embedding 模型的问题)。索引不存在时为 (None, 说明, None)。"""
    index = ProcessDocIndex.from_config(get_config())
    if not index.exists:
        return None, f"未找到工艺文件索引 {project_relative(index.persist_dir)}。", None
    try:
        index.embedder.embed_query("划痕")   # 加载 embedding 模型（只用本地缓存）
    except EmbeddingUnavailable as e:
        return index, None, str(e)
    return index, None, None


@st.cache_resource(show_spinner=False)
def get_lock() -> threading.Lock:
    return threading.Lock()


@st.cache_resource(show_spinner="正在打开质检数据库……")
def get_service() -> QualityService:
    index = get_index()[0]
    return QualityService.from_config(get_config(), get_detector()[0], db=APP_DB,
                                      cause_lookup=index.cause_lookup if index is not None else None)


@st.cache_resource(show_spinner=False)
def get_llm():
    return create_chat_model()


state = st.session_state
state.setdefault("qc_turns", [])
state.setdefault("qc_last_batch", None)

st.title("质检智能体")
settings = QualitySettings.from_config(get_config().get("quality", {}))
st.caption(
    f"模拟产线把测试集图片排给 {settings.line.n_machines} 个机台，YOLO 逐批检测，结果写入检测记录；同一机台连续 "
    f"{settings.warning_streak} 件的主缺陷为同一缺陷类别时发出缺陷预警，并附带工艺文件中的可能工艺原因。"
    "对话只能读取检测记录，数字来自工具；回答经代码核对，发现没有来源的数字等问题时在回答下方提示。"
)

# ---------- 状态与降级提示 ----------

try:
    llm_ready = load_llm_settings().has_api_key
except LLMConfigError as e:
    st.error(str(e))
    llm_ready = False
else:
    if not llm_ready:
        st.info(NO_KEY_MESSAGE)

detector, detector_error, device = get_detector()
if detector_error:
    st.error(f"YOLO 检测器不可用：{detector_error}。看板显示已有数据，处理按钮禁用。")
index, index_error, embed_error = get_index()
if index_error:
    st.warning(f"{index_error}缺陷预警不附带关联工艺原因摘要，对话中的工艺文件检索不可用。{RAG_HINT}")
elif embed_error:
    st.warning(f"embedding 模型不可用，对话中的工艺文件检索不可用（缺陷预警的关联工艺原因摘要不受影响）：{embed_error}")

try:
    service = get_service()
except FileNotFoundError as e:
    st.error(f"质检服务无法启动：{e}")
    st.stop()
except ValueError as e:
    st.error(f"页面数据库 {APP_DB} 与当前排产不一致：{e}")
    if st.button("清空页面数据库并重新开始", key="qc_force_reset"):
        QualityService.from_config(get_config(), detector, db=APP_DB, reset=True).close()
        st.rerun()
    st.stop()
lock = get_lock()


def clear_chat() -> None:
    state.qc_turns = []
    if "qc_agent" in state:
        state.qc_agent.reset()


def reset_db() -> None:
    with lock:
        service.reset()
    state.qc_last_batch = None
    clear_chat()


def process(n_batches: int | None) -> None:
    """处理 n_batches 批（None 表示处理到产线结束）。按钮的回调：在页面重绘之前运行，进度与按钮状态随之更新。"""
    new_warnings, n_pieces = [], 0
    try:
        with lock:
            while not service.line.done and (n_batches is None or n_batches > 0):
                result = service.process_next_batch()
                new_warnings += [w.to_dict() for w in result.new_warnings]
                n_pieces += len(result.pieces)
                n_batches = None if n_batches is None else n_batches - 1
    except Exception as e:  # noqa: BLE001 检测器或数据库出错：出错的这一批不写入
        state.qc_error = f"处理失败（{type(e).__name__}）：{e}"
    state.qc_last_batch = {"n_pieces": n_pieces, "new_warnings": new_warnings}


# ---------- 处理与进度 ----------

progress = service.progress()
cols = st.columns([1.2, 1.2, 1, 4], vertical_alignment="bottom")
can_process = detector_error is None and progress["remaining"] > 0
cols[0].button(f"处理下一批（{service.settings.batch_size} 件）", key="qc_next", on_click=process, args=(1,),
               disabled=not can_process, width="stretch")
cols[1].button("处理剩余全部", key="qc_all", on_click=process, args=(None,), disabled=not can_process, width="stretch")
cols[2].button("清空页面数据库", key="qc_reset", on_click=reset_db, disabled=progress["processed"] == 0,
               width="stretch", help=f"清空 {APP_DB} 中的检测记录与缺陷预警，产线回到第 1 件，并清空对话")
cols[3].caption(f"检测器：YOLO（{'GPU' if device == 'cuda' else 'CPU'}）；页面数据库 {APP_DB}，与命令行的数据库分开。")
if "qc_error" in state:
    st.error(state.pop("qc_error"))

st.progress(progress["processed"] / progress["total"] if progress["total"] else 0.0,
            text=f"处理进度：已处理 {progress['processed']} / {progress['total']} 件"
                 + (f"，下一件时间 {progress['next_time']}" if progress["next_time"] else "，产线已全部处理"))
last = state.qc_last_batch
if last:
    text = f"本次处理 {last['n_pieces']} 件"
    if last["new_warnings"]:
        text += "，新发出缺陷预警：" + "；".join(
            f"{w['machine_id']} 号机台 {w['defect_class_zh']}（{w['triggered_at']}）" for w in last["new_warnings"])
    st.caption(text)

# ---------- 看板与缺陷预警 ----------

queries = service.queries
summary = queries.machine_summary()
if summary["n_pieces"] == 0:
    st.info("页面数据库中还没有检测记录，点“处理下一批”开始。")
else:
    left, right = st.columns(2)
    with left:
        st.subheader("机台缺陷看板")
        st.plotly_chart(machine_defect_figure(summary), key="qc_dashboard")
    with right:
        st.subheader("机台趋势")
        machines = [m["machine_id"] for m in summary["machines"]]
        injection = settings.line.injection
        default = injection.machine_id if injection is not None and injection.machine_id in machines else machines[0]
        highlight = injection.defect_class if injection is not None else "scratches"
        machine = st.selectbox("机台", machines, index=machines.index(default), key="qc_machine",
                               format_func=lambda m: f"{m} 号机台")
        trend = queries.machine_trend(machine, last_buckets=12)
        st.plotly_chart(trend_figure(trend, highlight), key="qc_trend")
        streak = trend["current_streak"]
        st.caption(f"{machine} 号机台共 {trend['n_pieces']} 件；当前连续段："
                   + (f"{streak['defect_class_zh']} {streak['length']} 件" if streak["defect_class"] else "最后一件未检出缺陷"))

    st.subheader("最新缺陷预警")
    warnings = queries.recent_warnings(limit=10)
    if warnings["warnings"]:
        st.caption(f"共 {warnings['total']} 条，显示最近 {warnings['returned']} 条。{warnings['rule']}")
        st.dataframe(warning_rows(warnings), hide_index=True, width="stretch", key="qc_warnings")
    else:
        st.caption("还没有缺陷预警。")

# ---------- 对话 ----------


def show_turn(turn: QualityTurn) -> None:
    with st.chat_message("user"):
        st.markdown(turn.question)
        st.caption(f"提问时已处理 {turn.processed} 件")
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


def get_agent() -> QualityAgent:
    if "qc_agent" not in state:
        state.qc_agent = QualityAgent(QualityToolkit(service, index, lock=lock), get_llm())
    return state.qc_agent


st.divider()
head, clear = st.columns([6, 1], vertical_alignment="bottom")
head.subheader("对话")
clear.button("清空对话", key="qc_clear", on_click=clear_chat, disabled=not state.qc_turns, width="stretch")
if not llm_ready:
    st.caption("对话需要大模型 API key（见页面顶部的提示）。")

for past in state.qc_turns:
    show_turn(past)

suggested = None
for col, question in zip(st.columns(len(SUGGESTED_QUESTIONS)), SUGGESTED_QUESTIONS):
    if col.button(question, key=f"qc_suggest_{question}", disabled=not llm_ready, width="stretch"):
        suggested = question
typed = st.chat_input("向质检智能体提问，如：最近哪种缺陷最多？", key="qc_chat", disabled=not llm_ready)
question = typed or suggested
if question and llm_ready:
    try:
        agent = get_agent()
    except LLMConfigError as e:
        st.error(str(e))
    else:
        try:
            with st.spinner("质检智能体正在调用工具……"):
                turn = agent.ask(question)
        except Exception as e:  # noqa: BLE001 只显示异常类型：异常信息可能含接口返回的内容
            st.error(f"大模型调用失败（{type(e).__name__}），请检查网络与 .env 配置后重试。")
        else:
            state.qc_turns.append(turn)
            if any(c.name == "process_next_batch" for c in turn.tool_calls):
                st.rerun()   # 智能体处理了新的图片：重绘整页，看板与缺陷预警随之更新
            show_turn(turn)
