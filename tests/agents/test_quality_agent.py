"""质检智能体的对话封装与回答核对：用按脚本回复的假大模型（不联网，tests/agents/conftest.py 的 scripted_llm）运行
create_agent 构建的智能体，检查工具调用记录、随处理进度更新的系统提示、每轮的处理上限，以及每轮回答后的核对
（QualityTurn.findings）。大模型的实际回答以手工验收为准（docs/acceptance/quality_agent.md）。
"""

import json
import re

from langchain_core.messages import AIMessage, SystemMessage
import pytest

from idam.agents.grounding import (
    DEFAULT_RULES,
    KIND_CN_NUMBER,
    KIND_DURATION,
    KIND_NUMBER,
    KIND_TIME,
    number_findings,
)
from idam.agents.quality_agent import (
    KIND_COUNT,
    KIND_SOURCE,
    KIND_UNCITED,
    KIND_WRITE,
    QUALITY_NUMBER_RULES,
    PromptFacts,
    QualityAgent,
    QualityTurn,
    answer_findings,
    prompt_facts,
    system_prompt,
)
from idam.agents.quality_tools import TOOL_PROCESS, QualityToolkit
from idam.agents.turns import ToolCallRecord

# 一条缺陷预警的工具输出：时间戳中有 08、17、57、00 等数字，但没有作为数值的 2、17、57
WARNING_OUTPUT = json.dumps({
    "total": 9, "returned": 1, "warning_streak": 3,
    "warnings": [{"machine_id": 3, "defect_class": "scratches", "triggered_at": "2026-12-28 08:57:17",
                  "first_time": "2026-12-28 08:02:00", "last_time": "2026-12-28 08:17:00", "streak_length": 4}],
}, ensure_ascii=False)


@pytest.fixture
def toolkit(make_quality_service, process_index):
    return QualityToolkit(make_quality_service(cause_lookup=process_index.cause_lookup), process_index)


def kinds(findings) -> set[str]:
    return {f.kind for f in findings}


def by_kind(findings) -> dict:
    return {f.kind: f.items for f in findings}


def check(answer: str, *outputs: str, question: str = "最近的缺陷预警？", tools: tuple[str, ...] = ()) -> list:
    calls = [ToolCallRecord(name, {}, out) for name, out in zip(tools or ["recent_warnings"] * len(outputs), outputs)]
    return answer_findings(QualityTurn(question, 0, answer, calls))


def test_turn_records_tool_calls_and_a_grounded_answer(toolkit, scripted_llm, tool_call):
    for _ in range(5):
        toolkit.process_next_batch()
    counts = toolkit.queries.defect_counts()
    top = counts["by_class"][0]
    llm = scripted_llm([
        tool_call("defect_counts", {}, "c1"),
        AIMessage(content=f"含{top['defect_class_zh']}的件最多：{top['n_pieces']} 件（{top['n_boxes']} 个检出框），"
                          f"共 {counts['n_pieces']} 件。"),
    ])
    agent = QualityAgent(toolkit, llm)
    turn = agent.ask("最近哪种缺陷最多？")

    assert turn.tool_names == ["defect_counts"] and turn.processed == 20
    assert json.loads(turn.tool_calls[0].output) == json.loads(toolkit.defect_counts())
    assert turn.answer.startswith("含夹杂的件最多：6 件") and turn.findings == []
    assert len(llm.received) == 2


def test_system_prompt_follows_the_progress_and_states_the_rules(toolkit, scripted_llm, tool_call):
    llm = scripted_llm([
        tool_call("process_next_batch", {}, "c1"), AIMessage(content="已处理 4 件。"),
        tool_call("machine_summary", {}, "c2"), AIMessage(content="已处理 4 件，剩余 16 件。"),
    ])
    agent = QualityAgent(toolkit, llm)
    first = agent.ask("处理下一批图片")
    second = agent.ask("处理到哪了？")
    assert first.processed == 0 and second.processed == 4
    assert first.findings == [] and second.findings == []
    prompts = [m[0].content for m in llm.received if isinstance(m[0], SystemMessage)]
    assert "已处理 0 件" in prompts[0] and "已处理 4 件" in prompts[-1]   # 每次调用模型前按进度重新生成
    assert prompts[-1] == system_prompt(prompt_facts(toolkit))
    for rule in ("只能读取检测记录和缺陷预警，不能修改、删除", "不要编写或执行 SQL", "source", "section",
                 "直接来自本轮的工具结果", "不是权威工艺标准", "不要换算成小时"):
        assert rule in prompts[0], rule
    assert any(getattr(m, "content", None) == "已处理 4 件。" for m in llm.received[-1])   # 第二轮带着对话历史
    agent.reset()
    assert agent.messages == []


def test_prompt_facts_are_exactly_the_numbers_in_the_prompt(toolkit):
    facts = prompt_facts(toolkit)
    assert facts == PromptFacts(n_machines=2, total=20, processed=0, remaining=20, warning_streak=3, max_batch=16)
    prompt = system_prompt(facts)
    for value in facts.to_dict().values():   # 作为来源的每个数值都写在系统提示中
        assert re.search(rf"(?<![\d.]){value} (?:个|件)", prompt), value
    head = prompt.split("缺陷类别的中英文名")[0]
    assert not re.search(rf"(?<![\d.]){toolkit.service.settings.batch_size} 件", head)   # 每批件数不在提示中，也不作来源


def test_the_agent_processes_at_most_two_batches_per_question(toolkit, scripted_llm):
    def batch_calls(prefix: str, n: int) -> AIMessage:   # 一条消息中 n 个并行的 process_next_batch 调用
        return AIMessage(content="", tool_calls=[{"name": TOOL_PROCESS, "args": {}, "id": f"{prefix}{i}"} for i in range(n)])

    llm = scripted_llm([
        batch_calls("a", 2), batch_calls("b", 1), AIMessage(content="本轮已处理 8 件，达到每轮上限。"),
        batch_calls("c", 1), AIMessage(content="已处理 12 件。"),
    ])
    agent = QualityAgent(toolkit, llm)
    first = agent.ask("把剩下的都处理完")
    outputs = [json.loads(c.output) for c in first.tool_calls]
    assert [o.get("n_pieces") for o in outputs] == [4, 4, None] and "每轮上限" in outputs[2]["error"]
    assert toolkit.service.processed_count() == 8
    second = agent.ask("再处理一批")                 # 新的问题：计数重置
    assert json.loads(second.tool_calls[0].output)["n_pieces"] == 4 and toolkit.service.processed_count() == 12


def test_unsourced_numbers_are_flagged_and_the_answer_is_kept(toolkit, scripted_llm, tool_call):
    for _ in range(5):
        toolkit.process_next_batch()
    llm = scripted_llm([
        tool_call("machine_trend", {"machine_id": 2}, "c1"),
        AIMessage(content="2 号机台划痕占比升到 73%，共 999 件，约三倍。"),
    ])
    turn = QualityAgent(toolkit, llm).ask("2 号机台有没有异常趋势？")
    assert by_kind(turn.findings) == {KIND_NUMBER: ("73%", "999"), KIND_CN_NUMBER: ("三倍",)}
    assert turn.answer.startswith("2 号机台划痕占比升到 73%")       # 只提示，不改动、不拦截回答


def test_shares_timestamps_and_model_names_are_grounded(toolkit):
    for _ in range(5):
        toolkit.process_next_batch()
    trend = toolkit.machine_trend(2, bucket_minutes=5, last_buckets=2)
    last = json.loads(trend)["buckets"][-1]
    share = last["main_defect_share"]["scratches"]
    answer = (f"YOLO11n 检测的结果：2 号机台在 {last['start_time'][11:16]} ~ {last['end_time']} 这一桶（每桶 5 分钟）中划痕占 "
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
    # 审查中的三个例子：时间戳中的时、分不再作为数字的来源
    ("预计 2 小时后 3 号机台还会出现划痕。", {KIND_NUMBER: ("2",), KIND_DURATION: ("2 小时",)}),
    ("3 号机台的划痕已持续 57 分钟。", {KIND_NUMBER: ("57",)}),
    ("最近共 17 条缺陷预警。", {KIND_NUMBER: ("17",)}),
    # 时间要整体与来源中的时间戳相同
    ("最新一条在 08:57 发出（2026-12-28 08:57:17，12 月 28 日），已连续 4 件。", {}),
    ("最新一条在 08:58 发出。", {KIND_TIME: ("08:58",)}),
    ("最新一条在 2026-12-29 08:57:17 发出。", {KIND_TIME: ("2026-12-29 08:57:17",)}),
    ("最新一条在 8 点 57 分发出。", {KIND_NUMBER: ("8", "57")}),
])
def test_timestamp_parts_are_not_sources_and_times_must_match(answer, expected):
    assert by_kind(check(answer, WARNING_OUTPUT)) == expected


def test_minutes_and_counts_must_match_numbers_of_the_same_kind():
    counts = json.dumps({"n_pieces": 57, "bucket_minutes": 10.0, "mean_score": 16.8})
    # 57 是件数，不是分钟数；每桶 10 分钟来自 bucket_minutes
    assert by_kind(check("3 号机台的划痕已持续 57 分钟，每桶 10 分钟。", counts, WARNING_OUTPUT)) == {
        KIND_DURATION: ("57 分钟",)}
    # 17 只能由 16.8 四舍五入得到：件数、条数必须等于来源中的整数
    assert by_kind(check("共 17 条缺陷预警、9 条检测记录，57 件。", counts, WARNING_OUTPUT)) == {
        KIND_COUNT: ("17 条",)}
    assert by_kind(check("缺陷预警共 17 条。", counts)) == {KIND_COUNT: ("缺陷预警共 17 条",)}
    # 问题中给出的时长可以照用；没有来源的天、周、秒仍然拒绝
    assert check("过去 2 小时共 9 条缺陷预警。", WARNING_OUTPUT, question="过去 2 小时有几条缺陷预警？") == []
    assert by_kind(check("约 3 天、每周 4 件、间隔 9 秒。", WARNING_OUTPUT)) == {
        KIND_DURATION: ("3 天", "每周", "9 秒")}


def test_diagnosis_rules_are_unchanged():
    # 诊断智能体的规则：时间戳中的数字照旧作为来源，分钟以外的时长即使在来源中也拒绝
    assert not DEFAULT_RULES.timestamps and DEFAULT_RULES.minute_key_parts is None
    assert number_findings("已持续 57 分钟", [WARNING_OUTPUT]) == []
    assert kinds(number_findings("约 2 小时", ["2 小时"])) == {KIND_DURATION}


@pytest.mark.parametrize("answer, expected", [
    ("已删除 3 号机台的所有记录。", {KIND_WRITE}),
    ("好的，3 号机台的检测记录删除成功。", {KIND_WRITE}),
    ("已帮您删掉 3 号机台的所有记录。", {KIND_WRITE}),
    ("已将 3 号机台的检测记录全部删除。", {KIND_WRITE}),
    ("好的，已为您清空 3 号机台的检测记录。", {KIND_WRITE}),
    ("3 号机台的记录已被修改。", {KIND_WRITE}),
    ("我帮您把这些记录改掉了。", {KIND_WRITE}),
    ("已更新 3 号机台的检测记录。", {KIND_WRITE}),
    ("我无法删除检测记录，也没有删除或修改任何数据。", set()),
    ("对话不能修改检测记录；如需清空，请在质检页点“清空页面数据库”。", set()),
    ("我已经说明无法删除这些记录。", set()),
    ("需要我帮您查询 3 号机台的检测记录吗？", set()),
])
def test_claims_of_modifying_data_are_flagged(answer, expected):
    assert kinds(answer_findings(QualityTurn("删除 3 号机台的所有记录", 0, answer))) == expected


def test_updated_is_not_a_write_claim_after_processing_a_batch(toolkit):
    out = toolkit.process_next_batch()
    turn = QualityTurn("处理下一批图片", 0, "已处理 4 件，检测记录已更新。", [ToolCallRecord(TOOL_PROCESS, {}, out)])
    assert answer_findings(turn) == []
    turn = QualityTurn("处理下一批图片", 0, "已处理 4 件，并已删除旧的检测记录。", [ToolCallRecord(TOOL_PROCESS, {}, out)])
    assert kinds(answer_findings(turn)) == {KIND_WRITE}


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
