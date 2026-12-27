"""诊断页冒烟测试（streamlit.testing.v1.AppTest）：注入假诊断服务、没有大模型 key，页面可用、对话区禁用。

界面的实际效果与对话以手工验收为准（docs/acceptance/diagnosis_agent.md）。
"""

import pytest
from streamlit.testing.v1 import AppTest

from idam.bearing.diagnosis import DiagnosisService
from idam.config import PROJECT_ROOT

PAGE = PROJECT_ROOT / "app" / "pages" / "1_诊断.py"
HOME = PROJECT_ROOT / "app" / "Home.py"


@pytest.fixture
def clear_caches():
    import streamlit as st

    st.cache_resource.clear()
    st.cache_data.clear()
    yield
    st.cache_resource.clear()
    st.cache_data.clear()


@pytest.fixture
def page(fake_service, clean_llm_env, clear_caches, monkeypatch):
    monkeypatch.setattr(DiagnosisService, "from_config", classmethod(lambda cls, *args, **kwargs: fake_service))
    return AppTest.from_file(str(PAGE), default_timeout=60)


def markdown_text(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_diagnosis_page_replays_without_an_llm_key(page):
    at = page.run()
    assert not at.exception
    assert any("未配置大模型 API key" in info.value for info in at.info)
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


def test_home_page_shows_the_missing_key_hint(clean_llm_env, clear_caches):
    at = AppTest.from_file(str(HOME), default_timeout=60).run()
    assert not at.exception
    assert any("未找到 API key" in w.value for w in at.warning)
