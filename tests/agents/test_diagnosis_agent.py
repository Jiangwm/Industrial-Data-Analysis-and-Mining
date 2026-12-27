"""诊断智能体的对话封装：用按脚本回复的假大模型（不联网）检查工具调用记录、回答提取、随回放更新的系统提示，
以及每轮回答后的检查（AgentTurn.findings）。

大模型的实际回答与 LangGraph 编排的效果以手工验收为准（docs/acceptance/diagnosis_agent.md）。
"""

import json

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from idam.agents.diagnosis_agent import AgentTurn, DiagnosisAgent, ToolCallRecord, answer_findings, system_prompt
from idam.agents.diagnosis_tools import DiagnosisToolkit, ReplayContext
from idam.agents.grounding import KIND_DURATION, KIND_LOCATION, KIND_NUMBER, KIND_RISK, KIND_RUL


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


def make_agent(fake_service, snapshot_index: int, replies: list) -> tuple[DiagnosisAgent, ScriptedChatModel]:
    toolkit = DiagnosisToolkit(fake_service, ReplayContext("Bearing1_3", snapshot_index), ["Bearing1_3", "Bearing1_5"])
    llm = ScriptedChatModel(replies=replies, received=[])
    return DiagnosisAgent(toolkit, llm), llm


def test_turn_records_tool_calls_outputs_and_answer(fake_service):
    agent, llm = make_agent(fake_service, 100, [
        tool_call("diagnose_bearing", {}, "c1"),
        tool_call("get_evidence", {"snapshot_index": 100}, "c2"),
        AIMessage(content="失效部位为外圈，置信度 97.2%。"),
    ])
    turn = agent.ask("为什么判断是外圈故障？")

    assert turn.tool_names == ["diagnose_bearing", "get_evidence"]
    assert turn.tool_calls[1].args == {"snapshot_index": 100}
    assert json.loads(turn.tool_calls[0].output) == json.loads(agent.toolkit.diagnose())
    assert json.loads(turn.tool_calls[1].output) == json.loads(agent.toolkit.evidence())
    assert turn.answer == "失效部位为外圈，置信度 97.2%。"
    assert (turn.bearing_id, turn.snapshot_index) == ("Bearing1_3", 100)
    assert turn.findings == []  # 数字与结论都有来源
    assert len(llm.received) == 3  # 每次工具调用后再调用一次大模型


def test_system_prompt_follows_the_replay_and_history_is_kept(fake_service):
    agent, llm = make_agent(fake_service, 20, [
        tool_call("diagnose_bearing", {}, "c1"), AIMessage(content="设备正常。"),
        tool_call("diagnose_bearing", {}, "c2"), AIMessage(content="剩余寿命约 53.7 分钟。"),
    ])
    first = agent.ask("现在设备状态怎么样？")
    agent.context.snapshot_index = 100
    second = agent.ask("这个轴承还能用多久？")

    assert json.loads(first.tool_calls[0].output)["snapshot_index"] == 20
    assert json.loads(second.tool_calls[0].output)["snapshot_index"] == 100
    prompts = [m[0].content for m in llm.received if isinstance(m[0], SystemMessage)]
    n = fake_service.settings.n_consecutive
    assert prompts[0] == system_prompt(ReplayContext("Bearing1_3", 20), n)   # 每次调用前按回放状态重新生成
    assert prompts[-1] == system_prompt(ReplayContext("Bearing1_3", 100), n)
    # 第二轮带着第一轮的问答与工具结果
    assert any(getattr(m, "content", None) == "设备正常。" for m in llm.received[-1])
    assert first.findings == [] and second.findings == []

    agent.reset("Bearing1_5", 7)
    assert agent.messages == [] and (agent.context.bearing_id, agent.context.snapshot_index) == ("Bearing1_5", 7)


def test_unsourced_numbers_and_contradictions_in_an_answer_are_flagged(fake_service):
    agent, _ = make_agent(fake_service, 100, [
        tool_call("diagnose_bearing", {}, "c1"),
        AIMessage(content="剩余寿命估计 125.8 分钟，约 2 小时；失效部位为内圈，风险等级低，置信度 100%。"),
    ])
    turn = agent.ask("这个轴承还能用多久？")
    assert {f.kind for f in turn.findings} == {KIND_RUL, KIND_DURATION, KIND_LOCATION, KIND_RISK, KIND_NUMBER}
    assert turn.answer.startswith("剩余寿命估计 125.8 分钟")  # 只提示，不改动、不拦截回答


def test_answer_without_tool_calls_is_checked_against_the_current_report(fake_service):
    report = fake_service.diagnose("Bearing1_3", 20)
    turn = AgentTurn("现在设备状态怎么样？", "Bearing1_3", 20, "已触发预测，剩余寿命约 53.7 分钟，建议停机。")
    kinds = {f.kind for f in answer_findings(turn, report, fake_service.settings)}
    assert kinds == {KIND_NUMBER, KIND_RUL, "status"}


def test_numbers_from_the_question_and_other_diagnosed_snapshots_are_accepted(fake_service):
    report = fake_service.diagnose("Bearing1_3", 20)  # 当前未触发
    other = DiagnosisToolkit(fake_service, ReplayContext("Bearing1_3", 20), ["Bearing1_3", "Bearing1_5"]).diagnose("Bearing1_5", 40)
    turn = AgentTurn(
        "Bearing1_5 第 40 个快照怎么样？为什么判断是外圈故障？", "Bearing1_3", 20,
        "Bearing1_5 第 40 个快照已触发预测，失效部位为外圈，剩余寿命约 53.7 分钟，风险等级中。",
        [ToolCallRecord("diagnose_bearing", {"bearing_id": "Bearing1_5", "snapshot_index": 40}, other)],
    )
    assert answer_findings(turn, report, fake_service.settings) == []
    # 当前快照未触发时，回答问题中提到的部位“外圈”不算给出了失效部位
    turn = AgentTurn("为什么判断是外圈故障？", "Bearing1_3", 20, "尚未触发预测，不判断是否为外圈，风险等级低。")
    assert answer_findings(turn, report, fake_service.settings) == []
