"""两个智能体共用的一轮问答：在 create_agent 构建的状态图上运行一个问题，按顺序取出工具调用（名称、参数、输出）与回答。"""

from dataclasses import dataclass

from idam.llm import message_text


@dataclass
class ToolCallRecord:
    name: str
    args: dict
    output: str  # 工具返回的 JSON 字符串
    call_id: str | None = None


def run_turn(graph, history: list, question: str, recursion_limit: int) -> tuple[list, list[ToolCallRecord], str]:
    """在 history（之前的消息）之后提出 question，返回 (全部消息, 本轮按顺序的工具调用, 最终回答)。

    工具调用的输出按 tool_call_id 对应到 ToolMessage；最终回答为最后一条不带工具调用的 AIMessage（没有时为空字符串）。
    大模型调用失败时抛出原异常，调用方的对话历史不变。
    """
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    start = len(history)
    result = graph.invoke({"messages": [*history, HumanMessage(question)]}, config={"recursion_limit": recursion_limit})
    messages = list(result["messages"])
    new = messages[start + 1:]
    outputs = {m.tool_call_id: message_text(m.content) for m in new if isinstance(m, ToolMessage)}
    calls = [
        ToolCallRecord(c["name"], dict(c.get("args") or {}), outputs.get(c.get("id"), ""), c.get("id"))
        for m in new if isinstance(m, AIMessage) for c in (m.tool_calls or [])
    ]
    answers = [m for m in new if isinstance(m, AIMessage) and not m.tool_calls]
    return messages, calls, message_text(answers[-1].content) if answers else ""


def count_model_calls(messages: list) -> int:
    """对话历史中大模型的调用次数（AIMessage 的条数）。"""
    from langchain_core.messages import AIMessage

    return sum(isinstance(m, AIMessage) for m in messages)
