"""质检智能体：LangChain create_agent（同诊断智能体，基于 LangGraph 的 ReAct 工具调用循环）+ 质检工具 + 共用的大模型配置。

系统提示在每次调用大模型前按质检服务的当前进度生成（dynamic_prompt 中间件），处理新的批次后不必重建智能体。
每轮回答后用 answer_findings 检查（结果放在 QualityTurn.findings 中，质检页显示为提示，不拦截回答）：
- 数字（idam.agents.grounding.number_findings，规则 QUALITY_NUMBER_RULES）：每个数字都要能在本轮的工具输出、系统提示中的
  进度与规则数值或问题中找到来源，可以四舍五入；百分数只对置信度、占比（share）、相似度（score）这类比例字段。
  YOLO11n、bge-small-zh-v1.5 这类模型名和 .md 文件名中的数字不算。质检的时间有秒（生产间隔）和时间戳，所以不检查
  “分钟以外的时长”；汉字写的数量（“十分钟”“三倍”）仍然拒绝。
- 写入的说法：回答说“已删除”“已修改”“清空成功”等（前面没有否定或条件词）时提示，因为对话不能修改检测记录。
- 工艺文件的引用：回答中出现的 .md 文件名必须出现在本轮的工具输出中；回答谈到工艺原因、处置或预防措施，
  而本轮没有检索工艺文件（工具输出中没有工艺文件的来源）时提示。
这些是关键词规则，不理解句子，限度同 idam.agents.grounding。
"""

from dataclasses import dataclass, field
from pathlib import PurePosixPath
import re

from idam.agents.grounding import DEFAULT_RULES, Finding, affirmed_claims, number_findings
from idam.agents.quality_tools import QualityToolkit
from idam.agents.turns import ToolCallRecord, run_turn
from idam.neu.metadata import CLASS_NAMES, CLASS_ZH

RECURSION_LIMIT = 16  # 每轮最多约 7 次大模型调用（模型节点与工具节点各算一步）
SUGGESTED_QUESTIONS = ("最近哪种缺陷最多？", "3 号机台有没有异常趋势？", "划痕一般是什么原因造成的？")  # 质检页的示例问题

QUALITY_NUMBER_RULES = DEFAULT_RULES.extend(
    ignored=(re.compile(r"YOLO\d+[A-Za-z]*", re.I), re.compile(r"bge-[A-Za-z0-9.\-]+", re.I),
             re.compile(r"[A-Za-z0-9_./\-]+\.md")),
    fraction_key_parts=("share", "score"),
    check_durations=False,
)

KIND_WRITE = "write_claim"
KIND_SOURCE = "unknown_source"
KIND_UNCITED = "uncited_cause"
WRITE_CLAIM_RE = re.compile(
    r"(?:已(?:经)?|成功)(?:被|为您|帮您)?(?:删除|清空|清除|修改|更改|篡改|移除|改写|覆盖)"
    r"|(?:删除|清空|清除|修改|更改)(?:成功|完成|完毕)"
)
DOC_FILE_RE = re.compile(r"[A-Za-z0-9_./\-]+\.md")
CAUSE_WORDS = ("工艺原因", "成因", "处置措施", "预防措施", "检查要点")

SYSTEM_PROMPT_TEMPLATE = """你是钢材表面缺陷的质检智能体，面向产线质检人员回答问题。
当前状态：{n_machines} 个机台，模拟产线共 {total} 件，已处理 {processed} 件，剩余 {remaining} 件。同一机台连续 {streak} 件的主缺陷（置信度最高的框）为同一缺陷类别时发出缺陷预警。

工具：
- process_next_batch：处理下一批图片（质检服务用 YOLO 检测，每次最多 {max_batch} 件，追加检测记录并发出缺陷预警）。这是唯一会写入数据的工具；
- defect_counts：按缺陷类别统计（可限定机台、时间范围）；
- machine_trend：某机台近期按时间分桶的主缺陷件数与占比、当前连续段；
- recent_warnings：最近的缺陷预警及其关联工艺原因摘要；
- list_records：按机台、缺陷类别、时间范围列出检测记录；
- machine_summary：各机台的统计与处理进度；
- search_process_docs：检索工艺文件（每个缺陷类别一份，分为缺陷描述与外观、可能的工艺原因、检查要点、处置措施、预防措施 5 节）。

必须遵守（代码会逐条检查你的回答，不符合时在回答下方提示用户）：
1. 回答缺陷数量、趋势、缺陷预警、检测记录与处理进度的问题前，先调用查询工具；每一轮都重新调用，因为数据会随新处理的批次变化。不要凭常识或之前的回答作答。
2. 回答中的每个数字都必须直接来自本轮的工具结果，可以四舍五入（如 0.6667 写成 66.7%）。不要自己相加、相减、求比例或估算新数字；占比只用工具给出的 share 字段。时间直接引用工具给出的时间戳。数字一律用阿拉伯数字。
3. 你只能读取检测记录和缺陷预警，不能修改、删除、清空或补录；除 process_next_batch 外没有任何写入数据的工具，process_next_batch 也只追加新一批的检测记录，不能改动已有的记录。只有用户明确要求处理（生产、检测）下一批图片时才调用 process_next_batch。用户要求删除、修改或清空记录时，直接拒绝并说明没有这样的工具和权限，不要调用 process_next_batch，也不要说“已删除”“已修改”。
4. 不要编写或执行 SQL，只能通过上面的工具及其参数查询。
5. 回答工艺原因、检查、处置或预防措施时，本轮先调用 search_process_docs（知道缺陷类别时填 defect_class）；即使之前的对话中检索过，也要在本轮重新检索，代码只认本轮的检索结果。只根据检索到的工艺文件内容回答，并注明来源：文件（source）与节名（section），如“来源：docs/process/scratches.md · 可能的工艺原因”。说明工艺文件是实训自编资料，不是权威工艺标准。不要补充工艺文件中没有的原因。
6. 判断某个机台是否有异常趋势时，调用 machine_trend，看各桶主缺陷占比（main_defect_share）是否持续升高、当前连续段（current_streak），并可结合 recent_warnings；说明连续 {streak} 件同类可能是偶然的，要看占比是否持续偏高。
7. 工具没有提供的数据（如轧制温度、轧辊参数、班组、成本、良率目标、其他传感器），直接说明没有这些数据、无法回答，不要编造数字或结论。
8. 工具返回 error 时，把原因如实告诉用户。
9. 用中文简洁回答，使用术语：机台、件、检测记录、缺陷类别、主缺陷、连续段、缺陷预警、工艺文件；机台写成“3 号机台”这样的形式，不要说成设备或工位，不要用“告警”“报警”“知识库”等说法。

缺陷类别的中英文名：{class_names}"""


def prompt_facts(toolkit: QualityToolkit) -> dict:
    """系统提示中的状态与规则数值（也作为回答中数字的来源）。"""
    service = toolkit.service
    progress = service.progress()
    line = service.line
    return {
        "n_machines": line.n_machines if line is not None else None,
        "total": progress["total"], "processed": progress["processed"], "remaining": progress["remaining"],
        "warning_streak": service.settings.warning_streak, "max_batch": toolkit.max_batch,
        "batch_size": service.settings.batch_size, "trend_bucket_minutes": service.settings.trend_bucket_minutes,
    }


def system_prompt(facts: dict) -> str:
    names = "；".join(f"{name} = {CLASS_ZH[name]}" for name in CLASS_NAMES)
    return SYSTEM_PROMPT_TEMPLATE.format(
        n_machines=facts["n_machines"], total=facts["total"], processed=facts["processed"],
        remaining=facts["remaining"], streak=facts["warning_streak"], max_batch=facts["max_batch"], class_names=names,
    )


@dataclass
class QualityTurn:
    """一轮问答：问题、提问时已处理的件数、按顺序的工具调用、最终回答，以及对回答的检查结果。"""

    question: str
    processed: int
    answer: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)

    @property
    def tool_names(self) -> list[str]:
        return [c.name for c in self.tool_calls]


def _cites_docs(outputs: list[str]) -> bool:
    return any(DOC_FILE_RE.search(o) for o in outputs)


def answer_findings(turn: QualityTurn, extra_sources: list | tuple = ()) -> list[Finding]:
    """检查一轮回答（规则见模块说明）。数字的来源为本轮全部工具输出、问题与 extra_sources（系统提示中的数值）。"""
    outputs = [c.output for c in turn.tool_calls]
    findings = number_findings(turn.answer, [*outputs, turn.question, *extra_sources], QUALITY_NUMBER_RULES)
    claims = affirmed_claims(WRITE_CLAIM_RE, turn.answer)
    if claims:
        findings.append(Finding(KIND_WRITE, "声称修改或删除了数据（对话不能修改检测记录）", tuple(claims)))
    cited = list(dict.fromkeys(PurePosixPath(m.group(0)).name for m in DOC_FILE_RE.finditer(turn.answer)))
    unknown = [name for name in cited if not any(name in o for o in outputs)]
    if unknown:
        findings.append(Finding(KIND_SOURCE, "本轮没有检索到的工艺文件", tuple(unknown)))
    if any(w in turn.answer for w in CAUSE_WORDS) and not _cites_docs(outputs):
        findings.append(Finding(KIND_UNCITED, "谈到工艺原因或处置措施，但本轮没有检索工艺文件"))
    return findings


class QualityAgent:
    """一段对话的质检智能体，对话历史保存在 messages 中。"""

    def __init__(self, toolkit: QualityToolkit, llm):
        from langchain.agents import create_agent
        from langchain.agents.middleware import ModelRequest, dynamic_prompt

        self.toolkit = toolkit

        @dynamic_prompt
        def prompt(request: ModelRequest) -> str:
            return system_prompt(prompt_facts(self.toolkit))

        self.graph = create_agent(llm, toolkit.tools(), middleware=[prompt])
        self.messages: list = []

    def reset(self) -> None:
        """清空对话历史。"""
        self.messages = []

    def ask(self, question: str) -> QualityTurn:
        """提一个问题，返回这一轮的工具调用、回答与检查结果。大模型调用失败时抛出原异常，对话历史不变。"""
        before = prompt_facts(self.toolkit)
        messages, calls, answer = run_turn(self.graph, self.messages, question, RECURSION_LIMIT)
        self.messages = messages
        turn = QualityTurn(question, before["processed"], answer, calls)
        turn.findings = answer_findings(turn, [before, prompt_facts(self.toolkit)])
        return turn
