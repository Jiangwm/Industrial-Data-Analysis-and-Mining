"""诊断智能体的对话封装：用按脚本回复的假大模型（不联网）检查工具调用记录、回答提取与随回放更新的系统提示。

大模型的实际回答与 LangGraph 编排的效果以手工验收为准（docs/acceptance/diagnosis_agent.md）。
"""

import json

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from idam.agents.diagnosis_agent import DiagnosisAgent, system_prompt
from idam.agents.diagnosis_tools import DiagnosisToolkit, ReplayContext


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


def test_turn_records_tool_calls_outputs_and_answer(fake_service):
    context = ReplayContext("Bearing1_3", 100)
    toolkit = DiagnosisToolkit(fake_service, context, ["Bearing1_3"])
    llm = ScriptedChatModel(replies=[
        tool_call("diagnose_bearing", {}, "c1"),
        tool_call("get_evidence", {"snapshot_index": 100}, "c2"),
        AIMessage(content="失效部位为外圈，置信度 97.2%。"),
    ], received=[])
    agent = DiagnosisAgent(toolkit, llm)
    turn = agent.ask("为什么判断是外圈故障？")

    assert turn.tool_names == ["diagnose_bearing", "get_evidence"]
    assert turn.tool_calls[1].args == {"snapshot_index": 100}
    assert json.loads(turn.tool_calls[0].output) == json.loads(toolkit.diagnose())
    assert json.loads(turn.tool_calls[1].output) == json.loads(toolkit.evidence())
    assert turn.answer == "失效部位为外圈，置信度 97.2%。"
    assert (turn.bearing_id, turn.snapshot_index) == ("Bearing1_3", 100)
    assert len(llm.received) == 3  # 每次工具调用后再调用一次大模型


def test_system_prompt_follows_the_replay_and_history_is_kept(fake_service):
    context = ReplayContext("Bearing1_3", 20)
    toolkit = DiagnosisToolkit(fake_service, context, ["Bearing1_3"])
    llm = ScriptedChatModel(replies=[
        tool_call("diagnose_bearing", {}, "c1"), AIMessage(content="设备正常。"),
        tool_call("diagnose_bearing", {}, "c2"), AIMessage(content="剩余寿命约 53.7 分钟。"),
    ], received=[])
    agent = DiagnosisAgent(toolkit, llm)
    first = agent.ask("现在设备状态怎么样？")
    context.snapshot_index = 100
    second = agent.ask("这个轴承还能用多久？")

    assert json.loads(first.tool_calls[0].output)["snapshot_index"] == 20
    assert json.loads(second.tool_calls[0].output)["snapshot_index"] == 100
    prompts = [m[0].content for m in llm.received if isinstance(m[0], SystemMessage)]
    assert "第 20 个快照" in prompts[0] and "第 100 个快照" in prompts[-1]
    # 第二轮带着第一轮的问答与工具结果
    assert any(getattr(m, "content", None) == "设备正常。" for m in llm.received[-1])
    agent.reset()
    assert agent.messages == []


def test_system_prompt_states_the_grounding_rules():
    prompt = system_prompt(ReplayContext("Bearing1_3", 66))
    assert "Bearing1_3" in prompt and "第 66 个快照" in prompt
    assert "每个数字都必须直接来自工具结果" in prompt
    assert "triggered 为 false" in prompt and "如实说明设备正常" in prompt and "不给出失效部位" in prompt
    assert "不要编造" in prompt and "先调用工具" in prompt
