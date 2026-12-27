"""诊断智能体：LangChain create_agent（基于 LangGraph 的 ReAct 工具调用循环）+ 诊断工具 + OpenAI 兼容的大模型。

LangGraph 1.x 中 langgraph.prebuilt.create_react_agent 已弃用（LangGraphDeprecatedSinceV10，V2.0 移除），
官方迁移到 langchain.agents.create_agent，两者都编译为同样的 LangGraph 状态图（模型节点 ⇄ 工具节点）。

系统提示在每次调用大模型前按当前回放状态生成（dynamic_prompt 中间件），回放前进后不必重建智能体。
"""

from dataclasses import dataclass, field

from idam.agents.diagnosis_tools import DiagnosisToolkit, ReplayContext
from idam.bearing.diagnosis import FIELD_LABELS_ZH

RECURSION_LIMIT = 16  # 每轮最多约 7 次大模型调用（模型节点与工具节点各算一步）

SYSTEM_PROMPT_TEMPLATE = """你是轴承设备运维的诊断智能体，面向设备运维人员回答问题。
当前回放状态：轴承 {bearing_id}，已回放到第 {snapshot_index} 个快照（每分钟一个快照）。用户说“这个轴承”“现在”时，指这个轴承的这个快照。

工具：
- diagnose_bearing：诊断报告的全部数据字段（是否异常、是否已触发预测、失效部位与置信度、剩余寿命估计与区间、风险等级等）；
- get_anomaly_curve：异常分数曲线（阈值、第一个异常快照、每次触发与复位的快照、最近若干快照的分数）；
- get_evidence：诊断依据（关键特征相对健康基线的倍数、包络谱在故障特征频率处的峰值与命中情况）；
- list_test_bearings：可诊断的测试轴承与当前回放状态。
不填 bearing_id、snapshot_index 时，工具使用当前回放状态。

必须遵守：
1. 回答关于设备状态、异常、失效部位、剩余寿命、风险、特征或包络谱的问题前，先调用工具；每一轮都重新调用，因为回放进度可能已经变化。不要凭常识或之前的回答作答。
2. 回答中的每个数字都必须直接来自工具结果，可以四舍五入（如 0.9971 写成 99.7%，53.6853 写成 53.7）。不要换算单位（如分钟换算成小时）、相减求差或估算新数字。剩余寿命只用 rul_pred_min 和 rul_lower_min ~ rul_upper_min（分钟）回答，不要用寿命进度或快照序号推算。
3. triggered 为 false（未触发预测）时，如实说明设备正常：当前快照异常但连续异常快照不足 {n_consecutive} 个时，说明是偶发异常、继续观察。此时不给出失效部位和剩余寿命，也不要猜测可能的失效部位。
4. 解释失效部位时，以 diagnose_bearing 给出的失效部位与置信度（分类器结果）为准，get_evidence 给出的关键特征相对健康基线的倍数和包络谱命中的故障特征频率（FTF 保持架、BPFO 外圈、BPFI 内圈、BSF 滚动体）是佐证，不要说成“可以确认”。possibly_harmonic_of 不为空时，说明该峰可能只是 FTF 的倍频，仅凭包络谱分不清。
5. 工具没有提供的数据（如温度、润滑、转速变化、维修记录、其他传感器），直接说明没有这些数据、无法回答，不要编造数字或结论。
6. 工具返回 error 时，把原因如实告诉用户。
7. 用中文简洁回答，使用术语：轴承、快照、异常、失效部位、剩余寿命、健康基线、诊断报告；不要用“故障类型”“RUL 值”“报警”等说法。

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
    """一轮问答：问题、提问时的回放状态、按顺序的工具调用与最终回答。"""

    question: str
    bearing_id: str
    snapshot_index: int
    answer: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)

    @property
    def tool_names(self) -> list[str]:
        return [c.name for c in self.tool_calls]


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)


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

    def reset(self) -> None:
        self.messages = []

    def ask(self, question: str) -> AgentTurn:
        """提一个问题，返回这一轮的工具调用与回答。大模型调用失败时抛出原异常，对话历史不变。"""
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        bearing_id, snapshot_index = self.context.bearing_id, self.context.snapshot_index
        start = len(self.messages)
        result = self.graph.invoke(
            {"messages": [*self.messages, HumanMessage(question)]}, config={"recursion_limit": RECURSION_LIMIT},
        )
        messages = result["messages"]
        new = messages[start + 1:]
        outputs = {m.tool_call_id: _text(m.content) for m in new if isinstance(m, ToolMessage)}
        calls = [
            ToolCallRecord(c["name"], dict(c.get("args") or {}), outputs.get(c.get("id"), ""), c.get("id"))
            for m in new if isinstance(m, AIMessage) for c in (m.tool_calls or [])
        ]
        answers = [m for m in new if isinstance(m, AIMessage) and not m.tool_calls]
        answer = _text(answers[-1].content) if answers else ""
        self.messages = list(messages)
        return AgentTurn(question, bearing_id, snapshot_index, answer, calls)


def build_diagnosis_agent(toolkit: DiagnosisToolkit, llm=None) -> DiagnosisAgent:
    """llm 默认按共用配置创建（idam.llm.create_chat_model），没有 key 时抛出 LLMConfigError。"""
    if llm is None:
        from idam.llm import create_chat_model

        llm = create_chat_model()
    return DiagnosisAgent(toolkit, llm)
