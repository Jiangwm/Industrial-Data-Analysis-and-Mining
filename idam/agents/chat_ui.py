"""诊断页与质检页共用的对话区（依赖 Streamlit）：显示一轮问答、示例问题按钮与输入框、向智能体提问。

turn 为 AgentTurn 或 QualityTurn：都有 question、answer、tool_calls（ToolCallRecord 列表）、tool_names 与 findings。
"""

from collections.abc import Callable, Sequence
import json

from idam.llm import LLMConfigError

LLM_ERROR_HINT = "请检查网络与 .env 配置后重试。"


def show_turn(turn, context: str, findings_hint: str) -> None:
    """一轮问答：问题与提问时的状态（context），回答、核对提示（findings_hint + 发现的问题）与可展开的工具调用。"""
    import streamlit as st

    with st.chat_message("user"):
        st.markdown(turn.question)
        st.caption(context)
    with st.chat_message("assistant"):
        st.markdown(turn.answer or "（没有回答）")
        if turn.findings:
            st.warning(findings_hint + "\n\n" + "\n".join(f"- {f.describe()}" for f in turn.findings))
        if turn.tool_calls:
            with st.expander(f"工具调用 {len(turn.tool_calls)} 次：{'、'.join(turn.tool_names)}"):
                for call in turn.tool_calls:
                    st.markdown(f"`{call.name}({json.dumps(call.args, ensure_ascii=False)})`")
                    st.json(call.output, expanded=False)
        else:
            st.caption("本轮没有调用工具")


def question_input(prefix: str, questions: Sequence[str], placeholder: str, enabled: bool) -> str | None:
    """示例问题按钮（键 <prefix>_suggest_<问题>）与输入框（键 <prefix>_chat）；返回本次提交的问题，没有时为 None。"""
    import streamlit as st

    suggested = None
    for col, question in zip(st.columns(len(questions)), questions):
        if col.button(question, key=f"{prefix}_suggest_{question}", disabled=not enabled, width="stretch"):
            suggested = question
    typed = st.chat_input(placeholder, key=f"{prefix}_chat", disabled=not enabled)
    question = typed or suggested
    return question if question and enabled else None


def ask_agent(get_agent: Callable, question: str, spinner: str):
    """get_agent() 取得智能体后提问，返回这一轮；大模型配置有误或调用失败时显示错误并返回 None。

    调用失败时只显示异常类型：异常信息可能含接口返回的内容。
    """
    import streamlit as st

    try:
        agent = get_agent()
    except LLMConfigError as e:
        st.error(str(e))
        return None
    try:
        with st.spinner(spinner):
            return agent.ask(question)
    except Exception as e:  # noqa: BLE001
        st.error(f"大模型调用失败（{type(e).__name__}），{LLM_ERROR_HINT}")
        return None
