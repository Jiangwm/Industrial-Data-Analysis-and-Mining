"""质检页冒烟测试（streamlit.testing.v1.AppTest）：注入桩检测器的质检服务（临时文件 SQLite）与假 embedding 的工艺文件
索引，没有大模型 key。检查处理按钮与进度、机台缺陷看板、缺陷预警列表（附带关联工艺原因摘要）、清空页面数据库，以及
缺少索引、缺少检测器时的降级。界面的实际效果与对话以手工验收为准（docs/acceptance/quality_agent.md）。
"""

import pytest
from streamlit.testing.v1 import AppTest

from idam.agents.grounding import Finding
from idam.agents.quality_agent import QualityTurn
from idam.config import PROJECT_ROOT
from idam.neu.quality import QualityService
from idam.neu.quality import cli as quality_cli
from idam.neu.rag import ProcessDocIndex

PAGE = PROJECT_ROOT / "app" / "pages" / "2_质检.py"
HOME = PROJECT_ROOT / "app" / "Home.py"


@pytest.fixture
def patched(clean_llm_env, clear_caches, monkeypatch, make_quality_service, process_index, tmp_path):
    """替换检测器加载、质检服务与工艺文件索引的构造；返回记录页面调用参数的 dict，可改 index / detector_error。"""
    calls = {"index": process_index, "detector_error": None}

    def detector(config, device):
        calls["device"] = device
        if calls["detector_error"]:
            raise FileNotFoundError(calls["detector_error"])
        return object()

    def from_config(cls, config, detector, *, db=None, split=None, reset=False, cause_lookup=None):
        calls["db"], calls["cause_lookup"] = db, cause_lookup
        service = make_quality_service(db=tmp_path / "app.db", cause_lookup=cause_lookup)
        if reset:
            service.reset()
        return service

    monkeypatch.setattr(quality_cli, "yolo_detector", detector)
    monkeypatch.setattr(QualityService, "from_config", classmethod(from_config))
    monkeypatch.setattr(ProcessDocIndex, "from_config", classmethod(lambda cls, *a, **k: calls["index"]))
    return calls


def progress_text(at: AppTest) -> str:
    return at.get("progress")[0].proto.text


def test_quality_page_processes_batches_and_shows_the_dashboard_without_an_llm_key(patched):
    at = AppTest.from_file(str(PAGE), default_timeout=60).run()
    assert not at.exception
    assert any("未找到大模型 API key" in info.value for info in at.info)
    assert at.chat_input(key="qc_chat").proto.disabled
    assert patched["db"] == "results/neu/quality/app.db"                       # 页面用自己的数据库
    assert patched["cause_lookup"] == patched["index"].cause_lookup            # 缺陷预警附带工艺原因摘要
    assert "已处理 0 / 20 件" in progress_text(at)
    assert any("还没有检测记录" in info.value for info in at.info)
    assert at.button(key="qc_reset").disabled

    at.button(key="qc_next").click().run()
    assert not at.exception and "已处理 4 / 20 件" in progress_text(at)
    assert len(at.get("plotly_chart")) == 2                                    # 机台缺陷看板与机台趋势
    assert at.selectbox(key="qc_machine").options == ["1 号机台", "2 号机台"]

    at.button(key="qc_all").click().run()
    assert not at.exception and "已处理 20 / 20 件" in progress_text(at)
    assert at.button(key="qc_next").disabled and at.button(key="qc_all").disabled
    table = at.dataframe[0].value
    assert set(table["缺陷类别"]) == {"夹杂", "划痕"}
    assert table["关联工艺原因摘要"].str.contains("docs/process/").all()
    assert any("新发出缺陷预警" in c.value for c in at.caption)

    at.button(key="qc_reset").click().run()
    assert not at.exception and "已处理 0 / 20 件" in progress_text(at)
    assert len(at.dataframe) == 0


def test_quality_page_degrades_without_the_index_or_the_detector(patched, fake_embedder, tmp_path):
    patched["index"] = ProcessDocIndex(tmp_path / "missing", embedder=fake_embedder)
    patched["detector_error"] = "找不到检测器权重 best.pt"
    at = AppTest.from_file(str(PAGE), default_timeout=60).run()
    assert not at.exception
    assert any("未找到工艺文件索引" in w.value and "rag build" in w.value for w in at.warning)
    assert any("YOLO 检测器不可用" in e.value for e in at.error)
    assert at.button(key="qc_next").disabled and at.button(key="qc_all").disabled
    assert patched["cause_lookup"] is None


def test_warnings_without_an_index_have_no_cause_summary(patched, fake_embedder, tmp_path):
    patched["index"] = ProcessDocIndex(tmp_path / "missing", embedder=fake_embedder)
    at = AppTest.from_file(str(PAGE), default_timeout=60).run()
    at.button(key="qc_all").click().run()
    assert not at.exception
    assert set(at.dataframe[0].value["关联工艺原因摘要"]) == {"（无）"}


def test_past_turns_show_the_progress_and_findings(patched):
    finding = Finding("number", "没有来源的数字", ("17",))
    turn = QualityTurn("最近有几条缺陷预警？", 8, "共 17 条缺陷预警。", [], [finding])
    at = AppTest.from_file(str(PAGE), default_timeout=60)
    at.session_state["qc_turns"] = [turn]
    at.run()
    assert not at.exception and len(at.chat_message) == 2
    assert any("提问时已处理 8 件" in c.value for c in at.caption)
    assert any("找不到来源" in w.value and "没有来源的数字：17" in w.value for w in at.warning)
    assert any("共 17 条缺陷预警。" in m.value for m in at.markdown)   # 回答照常显示


def test_home_page_links_both_pages(clean_llm_env, clear_caches):
    at = AppTest.from_file(str(HOME), default_timeout=60).run()
    assert not at.exception
    assert any("质检页的处理、看板和缺陷预警照常可用" in w.value for w in at.warning)
