"""诊断报告：JSON 解析（代码块、前后文字、非法输出）、数字一律取自诊断服务、文字中的数字校验、中文渲染。"""

import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel
import pytest

from idam.agents.diagnosis_report import (
    REPORT_JSON_FIELDS,
    SOURCE_LLM,
    SOURCE_TEMPLATE,
    build_report_document,
    generate_report,
    parse_report_json,
    render_report_markdown,
    report_messages,
    template_text,
)
from idam.agents.grounding import ungrounded_numbers
from idam.bearing.diagnosis import FIELD_LABELS_ZH
from idam.bearing.metadata import FAILURE_LOCATION_ZH

LOCATION_NAMES = tuple(FAILURE_LOCATION_ZH.values())

GOOD_TEXT = {
    "summary": "截至第 100 个快照，Bearing1_3 已触发预测：失效部位为外圈（置信度 97.2%），剩余寿命约 53.7 分钟（区间 18.5~125.8 分钟），风险等级高。",
    "basis": "水平 RMS 为健康基线的 2.23 倍，包络谱在 BPFO（108.59 Hz）处的峰值为参考水平的 47.9 倍。",
    "actions": ["尽快安排停机检查。", "更换轴承前密切监测振动。"],
}


@pytest.fixture
def triggered(fake_service):
    return fake_service.diagnose("Bearing1_3", 100)


@pytest.fixture
def normal(fake_service):
    return fake_service.diagnose("Bearing1_3", 20)


@pytest.mark.parametrize("text", [
    json.dumps(GOOD_TEXT, ensure_ascii=False),
    "```json\n" + json.dumps(GOOD_TEXT, ensure_ascii=False, indent=2) + "\n```",
    "```\n" + json.dumps(GOOD_TEXT, ensure_ascii=False) + "\n```",
    "好的，报告如下：\n" + json.dumps(GOOD_TEXT, ensure_ascii=False) + "\n以上。",
])
def test_parse_plain_fenced_or_wrapped_json(text):
    assert parse_report_json(text) == GOOD_TEXT


@pytest.mark.parametrize("text", [None, "", "不是 JSON", "```json\n{\"summary\": \n```", "[1, 2, 3]", "{'summary': 'x'}"])
def test_invalid_output_is_not_parsed(text):
    assert parse_report_json(text) is None


def test_llm_text_is_used_and_numbers_come_from_the_service(triggered):
    doc = build_report_document(triggered, json.dumps(GOOD_TEXT, ensure_ascii=False))
    assert doc.data == triggered.to_dict()
    assert (doc.summary, doc.basis, doc.actions) == (GOOD_TEXT["summary"], GOOD_TEXT["basis"], GOOD_TEXT["actions"])
    assert doc.text_source == {"summary": SOURCE_LLM, "basis": SOURCE_LLM, "actions": SOURCE_LLM}
    assert doc.notes == [] and doc.corrections == {}
    out = doc.to_dict()
    assert set(REPORT_JSON_FIELDS) <= set(out)
    json.dumps(out, allow_nan=False)


def test_wrong_numbers_from_the_llm_never_reach_the_report(triggered):
    wrong = {
        "rul_pred_min": 999.0, "failure_location": "cage", "risk_level": "low", "anomaly_score": 0.12,
        "rul_lower_min": 18.5,  # 四舍五入后与诊断服务一致，不算改正
        "summary": "剩余寿命约 999 分钟，失效部位为保持架。",
        "basis": GOOD_TEXT["basis"],
        "actions": ["请在 24 小时内停机。"],
    }
    doc = build_report_document(triggered, "```json\n" + json.dumps(wrong, ensure_ascii=False) + "\n```")
    assert doc.data == triggered.to_dict()  # 数据字段全部来自诊断服务
    assert set(doc.corrections["overridden"]) == {"rul_pred_min", "failure_location", "risk_level", "anomaly_score"}
    assert doc.corrections["rejected_numbers"] == {"summary": ["999"], "actions": ["24"]}
    assert doc.text_source == {"summary": SOURCE_TEMPLATE, "basis": SOURCE_LLM, "actions": SOURCE_TEMPLATE}
    template = template_text(triggered)
    assert doc.summary == template["summary"] and doc.actions == template["actions"]
    markdown = render_report_markdown(doc)
    assert "999" not in markdown and "24 小时" not in markdown
    assert any("不一致" in n for n in doc.notes)
    assert ungrounded_numbers(markdown, [triggered.to_dict()]) == []


def test_generate_report_with_a_fake_llm_returning_fenced_json(triggered):
    llm = FakeListChatModel(responses=["```json\n" + json.dumps(GOOD_TEXT, ensure_ascii=False) + "\n```"])
    doc = generate_report(triggered, llm)
    assert doc.summary == GOOD_TEXT["summary"] and doc.data == triggered.to_dict()


def test_invalid_json_or_failed_call_falls_back_to_template(triggered):
    doc = generate_report(triggered, FakeListChatModel(responses=["抱歉，我无法生成报告。"]))
    assert doc.text_source == {"summary": SOURCE_TEMPLATE, "basis": SOURCE_TEMPLATE, "actions": SOURCE_TEMPLATE}
    assert any("不是合法的 JSON" in n for n in doc.notes)

    class Broken:
        def invoke(self, messages):
            raise ConnectionError("connection refused by test")

    doc = generate_report(triggered, Broken())
    assert doc.summary == template_text(triggered)["summary"]
    assert doc.notes == ["大模型调用失败（ConnectionError），文字部分由模板生成"]
    assert generate_report(triggered, None).notes == ["未配置大模型，文字部分由模板生成"]


def test_missing_text_fields_are_filled_from_the_template(triggered):
    doc = build_report_document(triggered, json.dumps({"summary": GOOD_TEXT["summary"], "actions": "尽快停机检查。"}, ensure_ascii=False))
    assert doc.text_source == {"summary": SOURCE_LLM, "basis": SOURCE_TEMPLATE, "actions": SOURCE_LLM}
    assert doc.actions == ["尽快停机检查。"] and doc.basis == template_text(triggered)["basis"]


def test_triggered_summary_must_name_the_predicted_failure_location(triggered):
    text = dict(GOOD_TEXT, summary="设备运行正常，继续观察。")
    doc = build_report_document(triggered, json.dumps(text, ensure_ascii=False))
    assert doc.text_source["summary"] == SOURCE_TEMPLATE and "外圈" in doc.summary


def test_rendered_report_contains_the_key_fields(triggered):
    markdown = render_report_markdown(build_report_document(triggered, json.dumps(GOOD_TEXT, ensure_ascii=False)))
    for name in ("bearing_id", "condition", "snapshot_index", "anomaly_score", "anomaly_threshold", "anomaly_start_index",
                 "failure_location", "failure_location_confidence", "rul_pred_min", "rul_lower_min", "rul_upper_min",
                 "key_feature_changes", "matched_fault_frequencies", "risk_level"):
        assert FIELD_LABELS_ZH[name] in markdown, name
    for text in ("Bearing1_3", "| 失效部位 | 外圈 |", "| 失效部位置信度 | 97.2% |", "| 剩余寿命估计（分钟） | 53.7 |",
                 "| 剩余寿命区间下限（分钟） | 18.5 |", "| 剩余寿命区间上限（分钟） | 125.8 |", "| 风险等级 | 高 |",
                 "| BPFO | 107.91 | 108.59 | 47.9 | 水平 |", "水平 RMS（h_rms）", "持续异常（已触发预测）",
                 GOOD_TEXT["summary"], "- 尽快安排停机检查。", "由大模型撰写"):
        assert text in markdown, text
    assert ungrounded_numbers(markdown, [triggered.to_dict()]) == []


def test_normal_snapshot_renders_as_normal_without_failure_location(normal):
    doc = build_report_document(normal, None)
    markdown = render_report_markdown(doc)
    assert doc.status == "normal" and "正常" in doc.summary
    assert "未触发，不给出失效部位与剩余寿命" in markdown
    assert f"| {FIELD_LABELS_ZH['failure_location']} |" not in markdown
    assert f"| {FIELD_LABELS_ZH['rul_pred_min']} |" not in markdown
    assert not any(name in markdown for name in LOCATION_NAMES)
    assert "| 风险等级 | 低 |" in markdown and "**命中的故障特征频率**\n\n无" in markdown


def test_llm_naming_a_failure_location_for_a_normal_snapshot_is_rejected(normal):
    text = {"summary": "设备正常，但可能存在早期外圈损伤。", "basis": "异常分数未超过阈值。", "actions": ["继续监测。"]}
    doc = build_report_document(normal, json.dumps(text, ensure_ascii=False))
    assert doc.text_source["summary"] == SOURCE_TEMPLATE and doc.text_source["basis"] == SOURCE_LLM
    assert not any(name in render_report_markdown(doc) for name in LOCATION_NAMES)


def test_occasional_anomaly_is_reported_as_watch(fake_service):
    doc = build_report_document(fake_service.diagnose("Bearing1_3", 12), None)
    assert doc.status == "watch" and "偶发异常" in doc.summary
    assert "偶发异常（未触发预测）" in render_report_markdown(doc)


def test_report_prompt_carries_the_diagnosis_json(triggered):
    system, human = report_messages(triggered)
    assert "只输出一个 JSON 对象" in system.content and "summary" in system.content
    data = json.loads(human.content.split("\n", 1)[1])
    assert data["rul_pred_min"] == round(triggered.rul_pred_min, 4) and data["failure_location_zh"] == "外圈"
