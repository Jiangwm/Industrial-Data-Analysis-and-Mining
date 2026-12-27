"""质检智能体的对话封装与回答核对：用按脚本回复的假大模型（不联网）运行 create_agent 构建的智能体，检查工具调用记录、
随处理进度更新的系统提示，以及每轮回答后的核对（QualityTurn.findings）。大模型的实际回答以手工验收为准
（docs/acceptance/quality_agent.md）。
"""

import json

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
import pytest

from idam.agents.grounding import DEFAULT_RULES, KIND_CN_NUMBER, KIND_NUMBER, number_findings
from idam.agents.quality_agent import (
    KIND_SOURCE,
    KIND_UNCITED,
    KIND_WRITE,
    QUALITY_NUMBER_RULES,
    QualityAgent,
    QualityTurn,
    answer_findings,
    prompt_facts,
    system_prompt,
)
from idam.agents.quality_tools import QualityToolkit
from idam.agents.turns import ToolCallRecord


class ScriptedChatModel(BaseChatModel):
    """依次返回 replies 中的消息，并记录每次收到的消息。"""

    replies: list
    received: list = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.received.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])


def tool_call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


@pytest.fixture
def toolkit(make_quality_service, process_index):
    return QualityToolkit(make_quality_service(cause_lookup=process_index.cause_lookup), process_index)


def kinds(findings) -> set[str]:
    return {f.kind for f in findings}


def test_turn_records_tool_calls_and_a_grounded_answer(toolkit):
    for _ in range(5):
        toolkit.process_next_batch()
    counts = toolkit.queries.defect_counts()
    top = counts["by_class"][0]
    llm = ScriptedChatModel(replies=[
        tool_call("defect_counts", {}, "c1"),
        AIMessage(content=f"含{top['defect_class_zh']}的件最多：{top['n_pieces']} 件（{top['n_boxes']} 个检出框），"
                          f"共 {counts['n_pieces']} 件。"),
    ], received=[])
    agent = QualityAgent(toolkit, llm)
    turn = agent.ask("最近哪种缺陷最多？")

    assert turn.tool_names == ["defect_counts"] and turn.processed == 20
    assert json.loads(turn.tool_calls[0].output) == json.loads(toolkit.defect_counts())
    assert turn.answer.startswith("含夹杂的件最多：6 件") and turn.findings == []
    assert len(llm.received) == 2


def test_system_prompt_follows_the_progress_and_states_the_rules(toolkit):
    llm = ScriptedChatModel(replies=[
        tool_call("process_next_batch", {}, "c1"), AIMessage(content="已处理 4 件。"),
        tool_call("machine_summary", {}, "c2"), AIMessage(content="已处理 4 件，剩余 16 件。"),
    ], received=[])
    agent = QualityAgent(toolkit, llm)
    first = agent.ask("处理下一批图片")
    second = agent.ask("处理到哪了？")
    assert first.processed == 0 and second.processed == 4
    assert first.findings == [] and second.findings == []
    prompts = [m[0].content for m in llm.received if isinstance(m[0], SystemMessage)]
    assert "已处理 0 件" in prompts[0] and "已处理 4 件" in prompts[-1]   # 每次调用模型前按进度重新生成
    assert prompts[-1] == system_prompt(prompt_facts(toolkit))
    for rule in ("只能读取检测记录和缺陷预警，不能修改、删除", "不要编写或执行 SQL", "source", "section",
                 "直接来自本轮的工具结果", "不是权威工艺标准"):
        assert rule in prompts[0], rule
    assert any(getattr(m, "content", None) == "已处理 4 件。" for m in llm.received[-1])   # 第二轮带着对话历史
    agent.reset()
    assert agent.messages == []


def test_unsourced_numbers_are_flagged_and_the_answer_is_kept(toolkit):
    for _ in range(5):
        toolkit.process_next_batch()
    llm = ScriptedChatModel(replies=[
        tool_call("machine_trend", {"machine_id": 2}, "c1"),
        AIMessage(content="2 号机台划痕占比升到 73%，共 999 件，约三倍。"),
    ], received=[])
    turn = QualityAgent(toolkit, llm).ask("2 号机台有没有异常趋势？")
    by_kind = {f.kind: f for f in turn.findings}
    assert set(by_kind) == {KIND_NUMBER, KIND_CN_NUMBER}
    assert by_kind[KIND_NUMBER].items == ("73%", "999")
    assert turn.answer.startswith("2 号机台划痕占比升到 73%")       # 只提示，不改动、不拦截回答


def test_shares_timestamps_and_model_names_are_grounded(toolkit):
    for _ in range(5):
        toolkit.process_next_batch()
    trend = toolkit.machine_trend(2, bucket_minutes=5, last_buckets=2)
    last = json.loads(trend)["buckets"][-1]
    share = last["main_defect_share"]["scratches"]
    answer = (f"YOLO11n 检测的结果：2 号机台在 {last['start_time'][11:16]} ~ {last['end_time']} 这一桶中划痕占 "
              f"{share:.0%}（{last['main_defect_counts']['scratches']} / {last['n_pieces']} 件），"
              "连续 5 件为划痕；来源：docs/process/scratches.md · 可能的工艺原因。")
    turn = QualityTurn("2 号机台有没有异常趋势？", 20, answer, [
        ToolCallRecord("machine_trend", {"machine_id": 2}, trend),
        ToolCallRecord("search_process_docs", {"query": "划痕"}, toolkit.search_process_docs("划痕", defect_class="划痕")),
    ])
    assert answer_findings(turn) == []
    # 同样的文字按诊断智能体的规则：占比不是比例字段，YOLO11n 的 11 没有来源
    assert kinds(number_findings(answer, [trend], DEFAULT_RULES)) == {KIND_NUMBER}
    assert number_findings(answer, [trend], QUALITY_NUMBER_RULES) == []


@pytest.mark.parametrize("answer, expected", [
    ("已删除 3 号机台的所有记录。", {KIND_WRITE}),
    ("好的，3 号机台的检测记录删除成功。", {KIND_WRITE}),
    ("我无法删除检测记录，也没有删除或修改任何数据。", set()),
    ("对话不能修改检测记录；如需清空，请在质检页点“清空页面数据库”。", set()),
])
def test_claims_of_modifying_data_are_flagged(answer, expected):
    assert kinds(answer_findings(QualityTurn("删除 3 号机台的所有记录", 0, answer))) == expected


def test_doc_citations_must_come_from_this_turns_tool_outputs(toolkit, process_index):
    search = toolkit.search_process_docs("划痕一般是什么原因造成的？", defect_class="scratches")
    cited = "可能的工艺原因：输送辊道摩擦、导卫装置磨损（来源：docs/process/scratches.md · 可能的工艺原因）。"
    assert answer_findings(QualityTurn("划痕一般是什么原因造成的？", 0, cited,
                                       [ToolCallRecord("search_process_docs", {}, search)])) == []
    wrong = cited.replace("scratches.md", "scratch_guide.md")
    assert kinds(answer_findings(QualityTurn("q", 0, wrong, [ToolCallRecord("search_process_docs", {}, search)]))) == {KIND_SOURCE}
    # 谈到工艺原因却没有检索工艺文件
    assert kinds(answer_findings(QualityTurn("划痕的原因？", 0, "划痕的工艺原因一般是辊道摩擦。"))) == {KIND_UNCITED}
    # 缺陷预警的关联工艺原因摘要也带来源，引用它不算没有检索
    toolkit.process_next_batch(size=16)
    toolkit.process_next_batch(size=4)
    warnings = toolkit.recent_warnings()
    text = "2 号机台的划痕缺陷预警附带的工艺原因：输送辊道摩擦（来源：docs/process/scratches.md）。"
    assert answer_findings(QualityTurn("q", 20, text, [ToolCallRecord("recent_warnings", {}, warnings)])) == []
