"""诊断页冒烟测试（streamlit.testing.v1.AppTest）：注入假诊断服务、没有大模型 key，页面可用、对话区禁用。

界面的实际效果与对话以手工验收为准（docs/acceptance/diagnosis_agent.md）。
"""

import pytest
from streamlit.testing.v1 import AppTest

from idam import config as config_module
from idam.agents.diagnosis_agent import AgentTurn
from idam.agents.grounding import Finding
from idam.bearing.diagnosis import DiagnosisService
from idam.config import PROJECT_ROOT

PAGE = PROJECT_ROOT / "app" / "pages" / "1_诊断.py"
HOME = PROJECT_ROOT / "app" / "Home.py"


@pytest.fixture
def page(fake_service, clean_llm_env, clear_caches, monkeypatch):
    monkeypatch.setattr(DiagnosisService, "from_config", classmethod(lambda cls, *args, **kwargs: fake_service))
    # 假诊断服务用工况 1 的轴承，所以把划分方案定为 within_bearing_time，与 configs/bearing.toml 当前的 split 无关
    real_load_config = config_module.load_config
    monkeypatch.setattr(config_module, "load_config",
                        lambda path: {**real_load_config(path), "split": "within_bearing_time"})
    return AppTest.from_file(str(PAGE), default_timeout=60)


def markdown_text(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def fake_turn(k: int, answer: str = "剩余寿命约 53.7 分钟。", findings=()) -> AgentTurn:
    """不调用大模型的一轮问答（Bearing1_1 第 k 个快照），直接放进会话状态。"""
    return AgentTurn("这个轴承还能用多久？", "Bearing1_1", k, answer, [], list(findings))


def test_diagnosis_page_replays_without_an_llm_key(page):
    at = page.run()
    assert not at.exception
    assert any("未找到大模型 API key" in info.value for info in at.info)
    assert at.chat_input(key="diag_chat").proto.disabled
    assert at.button(key="diag_report_llm").disabled
    assert at.selectbox(key="diag_bearing").options == ["Bearing1_1", "Bearing1_2", "Bearing1_3", "Bearing1_4", "Bearing1_5"]
    assert at.slider(key="diag_k").value == 1
    assert "诊断报告：Bearing1_1，第 1 个快照" in markdown_text(at) and "设备运行正常" in markdown_text(at)
    assert len(at.get("plotly_chart")) == 1

    at.button(key="diag_next").click().run()
    assert not at.exception and at.slider(key="diag_k").value == 2

    at.slider(key="diag_k").set_value(40).run()  # 假服务第 32 个快照起触发预测
    text = markdown_text(at)
    assert "| 失效部位 | 外圈 |" in text and "| 剩余寿命估计（分钟） | 53.7 |" in text
    assert at.metric[0].value == "已触发预测"

    at.selectbox(key="diag_bearing").select("Bearing1_5").run()
    assert not at.exception and at.slider(key="diag_k").value == 1


def test_chat_is_cleared_when_the_replay_goes_back_or_the_bearing_changes(page):
    page.session_state["diag_k"] = 40
    page.session_state["diag_turns"] = [fake_turn(40)]
    at = page.run()
    assert not at.exception and len(at.chat_message) == 2  # 问题与回答
    at.button(key="diag_next").click().run()               # 前进：保留
    assert len(at.chat_message) == 2
    at.button(key="diag_prev").click().run()               # 回到提问时的第 40 个快照：保留
    assert len(at.chat_message) == 2
    at.button(key="diag_prev").click().run()               # 第 39 个快照早于提问时的快照：清空
    assert not at.exception and len(at.chat_message) == 0 and at.session_state["diag_turns"] == []

    at.session_state["diag_turns"] = [fake_turn(39)]
    at.run()
    assert len(at.chat_message) == 2
    at.selectbox(key="diag_bearing").select("Bearing1_5").run()  # 换轴承：清空
    assert not at.exception and len(at.chat_message) == 0

    at.session_state["diag_turns"] = [fake_turn(1, answer="设备正常。")]
    at.selectbox(key="diag_bearing").select("Bearing1_1").run()
    at.session_state["diag_turns"] = [fake_turn(1, answer="设备正常。")]
    at.run()
    assert len(at.chat_message) == 2
    at.button(key="diag_reset").click().run()  # 重置：清空
    assert len(at.chat_message) == 0


def test_findings_are_shown_under_the_answer(page):
    finding = Finding("duration", "分钟以外的时长", ("2 小时",))
    page.session_state["diag_turns"] = [fake_turn(1, "剩余寿命约 2 小时。", [finding])]
    at = page.run()
    assert not at.exception
    assert any("找不到来源" in w.value and "分钟以外的时长：2 小时" in w.value for w in at.warning)
    assert "剩余寿命约 2 小时。" in markdown_text(at)  # 回答照常显示


def test_home_page_shows_the_missing_key_hint(clean_llm_env, clear_caches):
    at = AppTest.from_file(str(HOME), default_timeout=60).run()
    assert not at.exception
    assert any("未找到大模型 API key" in w.value for w in at.warning)
