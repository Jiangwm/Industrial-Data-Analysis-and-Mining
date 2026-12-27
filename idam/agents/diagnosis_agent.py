"""诊断智能体：LangChain create_agent（基于 LangGraph 的 ReAct 工具调用循环）+ 诊断工具 + OpenAI 兼容的大模型。

LangGraph 1.x 中 langgraph.prebuilt.create_react_agent 已弃用（LangGraphDeprecatedSinceV10，V2.0 移除），
官方迁移到 langchain.agents.create_agent，两者都编译为同样的 LangGraph 状态图（模型节点 ⇄ 工具节点）。

系统提示在每次调用大模型前按当前回放状态生成（dynamic_prompt 中间件），回放前进后不必重建智能体。
每轮回答后用 idam.agents.grounding 检查（answer_findings），结果放在 AgentTurn.findings 中，由诊断页显示为提示，
不拦截回答。
"""

from dataclasses import dataclass, field
import json

from idam.agents.diagnosis_payload import diagnosis_payload, rules_payload
from idam.agents.diagnosis_tools import TOOL_DIAGNOSE, DiagnosisToolkit, ReplayContext
from idam.agents.grounding import Facts, Finding, check_text, location_mentions
from idam.bearing.diagnosis import FIELD_LABELS_ZH, DiagnosisReport, DiagnosisSettings
from idam.llm import message_text

RECURSION_LIMIT = 16  # 每轮最多约 7 次大模型调用（模型节点与工具节点各算一步）
SUGGESTED_QUESTIONS = ("现在设备状态怎么样？", "这个轴承还能用多久？", "为什么判断是外圈故障？")  # 诊断页的示例问题，验收脚本也用

SYSTEM_PROMPT_TEMPLATE = """你是轴承设备运维的诊断智能体，面向设备运维人员回答问题。
当前回放状态：轴承 {bearing_id}，已回放到第 {snapshot_index} 个快照（每分钟一个快照）。用户说“这个轴承”“现在”时，指这个轴承的这个快照。

工具：
- diagnose_bearing：诊断报告的数据字段（是否异常、是否已触发预测、失效部位与置信度、剩余寿命估计与区间、风险等级等）；
- get_anomaly_curve：异常分数曲线（阈值、第一个异常快照、每次触发与复位的快照、最近若干快照的分数）；
- get_evidence：诊断依据（关键特征相对健康基线的倍数、包络谱在故障特征频率处的峰值与命中情况）；
- list_test_bearings：可诊断的测试轴承与当前回放状态。
不填 bearing_id、snapshot_index 时，工具使用当前回放状态。

必须遵守（代码会逐条检查你的回答，不符合时在回答下方提示用户）：
1. 回答关于设备状态、异常、失效部位、剩余寿命、风险、特征或包络谱的问题前，先调用工具；每一轮都重新调用，因为回放进度可能已经变化。不要凭常识或之前的回答作答。
2. 回答中的每个数字都必须直接来自本轮的工具结果，可以四舍五入（如 0.8734 写成 87.3%，12.3456 写成 12.3）。数字一律用阿拉伯数字；只有置信度、概率这类比例写成百分数。时长只用分钟，不要换算成小时、天，不要相减求差或估算新数字，也不要给出具体的巡检周期。
3. 剩余寿命估计只说 rul_pred_min，区间说成“区间 a ~ b 分钟”（rul_lower_min、rul_upper_min），不要把区间的上下限说成估计值，不要用快照序号推算。
4. triggered 为 false（未触发预测）时，如实说明设备正常、尚未触发预测，并给出风险等级（risk_level_zh）：当前快照异常但连续异常快照不足 {n_consecutive} 个时，说明是偶发异常、继续观察。此时不给出失效部位和剩余寿命，不写任何失效部位名称（即使用户问到某个部位，也只说尚未触发预测、不给出失效部位），也不建议停机。
5. 解释失效部位时，以 diagnose_bearing 给出的失效部位与置信度（分类器结果）为准，get_evidence 给出的关键特征相对健康基线的倍数和包络谱命中的故障特征频率是佐证，不要说成“可以确认”。故障特征频率用代号（FTF、BPFO、BPFI、BSF）称呼；回答中只能出现诊断服务给出的那一个失效部位名称，不要提其他失效部位（也不要说“不是某某”），不要列出其他失效部位的概率（failure_location_probabilities 只用来核对置信度）。possibly_harmonic_of 不为空时，说明该峰可能只是 FTF 的倍频，仅凭包络谱分不清。
6. 风险等级只说 risk_level_zh 给出的等级，可以说明它满足的那条规则，不要复述其他风险等级的规则。
7. 工具没有提供的数据（如温度、润滑、转速变化、维修记录、其他传感器），直接说明没有这些数据、无法回答，不要编造数字或结论。
8. 工具返回 error 时，把原因如实告诉用户。
9. 用中文简洁回答，使用术语：轴承、快照、异常、失效部位、剩余寿命、健康基线、诊断报告；不要用“故障类型”“RUL 值”“报警”等说法。

诊断报告字段的中文名：{field_labels}"""


def system_prompt(context: ReplayContext, n_consecutive: int = 3) -> str:
    labels = "；".join(f"{k} = {v}" for k, v in FIELD_LABELS_ZH.items())
    return SYSTEM_PROMPT_TEMPLATE.format(
        bearing_id=context.bearing_id, snapshot_index=context.snapshot_index,
        n_consecutive=n_consecutive, field_labels=labels,
    )


@dataclass
class ToolCallRecord:
    name: str
    args: dict
    output: str  # 工具返回的 JSON 字符串
    call_id: str | None = None


@dataclass
class AgentTurn:
    """一轮问答：问题、提问时的回放状态、按顺序的工具调用、最终回答，以及对回答的检查结果。"""

    question: str
    bearing_id: str
    snapshot_index: int
    answer: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)  # answer_findings 的结果，空表示没有发现问题

    @property
    def tool_names(self) -> list[str]:
        return [c.name for c in self.tool_calls]


def answer_findings(turn: AgentTurn, report: DiagnosisReport | None, settings: DiagnosisSettings) -> list[Finding]:
    """检查一轮回答（grounding.check_text）。

    数字的来源：本轮全部工具输出、提问时回放状态下的诊断报告（report，与 diagnose_bearing 的输出相同）与判断规则、
    以及问题本身（用户给出的快照序号等）。类别对照 report 与本轮 diagnose_bearing 的每个输出（可能是其他快照或轴承），
    与其中任何一个一致就不算矛盾；问题中提到的失效部位允许出现在回答中（如“为什么判断是外圈故障？”的回答说尚未触发）。
    report 为 None（诊断服务出错）时只用工具输出。
    """
    sources: list = [c.output for c in turn.tool_calls] + [turn.question]
    facts: list[Facts] = []
    if report is not None:
        sources += [diagnosis_payload(report, settings), rules_payload(settings)]
        facts.append(Facts.of(report))
    for call in turn.tool_calls:
        if call.name != TOOL_DIAGNOSE:
            continue
        try:
            out = json.loads(call.output)
        except ValueError:
            continue
        if isinstance(out, dict) and "error" not in out:
            facts.append(Facts.of(out))
    return check_text(turn.answer, sources, facts, location_mentions(turn.question))


class DiagnosisAgent:
    """一段对话的诊断智能体。context 由调用方更新（诊断页的回放、验收脚本），对话历史保存在 messages 中。"""

    def __init__(self, toolkit: DiagnosisToolkit, llm):
        from langchain.agents import create_agent
        from langchain.agents.middleware import ModelRequest, dynamic_prompt

        self.toolkit = toolkit
        self.context = toolkit.context
        n_consecutive = toolkit.service.settings.n_consecutive

        @dynamic_prompt
        def prompt(request: ModelRequest) -> str:
            return system_prompt(self.context, n_consecutive)

        self.graph = create_agent(llm, toolkit.tools(), middleware=[prompt])
        self.messages: list = []

    def reset(self, bearing_id: str | None = None, snapshot_index: int | None = None) -> None:
        """清空对话历史；给出时同时把回放状态改为 (bearing_id, snapshot_index)。"""
        self.messages = []
        if bearing_id is not None:
            self.context.bearing_id = bearing_id
        if snapshot_index is not None:
            self.context.snapshot_index = snapshot_index

    def _current_report(self, bearing_id: str, snapshot_index: int) -> DiagnosisReport | None:
        try:
            return self.toolkit.service.diagnose(bearing_id, snapshot_index)
        except (FileNotFoundError, KeyError, ValueError, TypeError):
            return None

    def ask(self, question: str) -> AgentTurn:
        """提一个问题，返回这一轮的工具调用、回答与检查结果。大模型调用失败时抛出原异常，对话历史不变。"""
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        bearing_id, snapshot_index = self.context.bearing_id, self.context.snapshot_index
        start = len(self.messages)
        result = self.graph.invoke(
            {"messages": [*self.messages, HumanMessage(question)]}, config={"recursion_limit": RECURSION_LIMIT},
        )
        messages = result["messages"]
        new = messages[start + 1:]
        outputs = {m.tool_call_id: message_text(m.content) for m in new if isinstance(m, ToolMessage)}
        calls = [
            ToolCallRecord(c["name"], dict(c.get("args") or {}), outputs.get(c.get("id"), ""), c.get("id"))
            for m in new if isinstance(m, AIMessage) for c in (m.tool_calls or [])
        ]
        answers = [m for m in new if isinstance(m, AIMessage) and not m.tool_calls]
        answer = message_text(answers[-1].content) if answers else ""
        self.messages = list(messages)
        turn = AgentTurn(question, bearing_id, snapshot_index, answer, calls)
        turn.findings = answer_findings(turn, self._current_report(bearing_id, snapshot_index), self.toolkit.service.settings)
        return turn
