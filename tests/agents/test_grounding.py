"""核对文字中的数字是否来自工具结果（诊断报告文字校验与验收检查共用）。"""

import json

from idam.agents.grounding import collect_numbers, extract_numbers, mentions_value, ungrounded_numbers

TOOL_OUTPUT = json.dumps({
    "bearing_id": "Bearing1_3", "condition": "35Hz12kN", "snapshot_index": 100, "rul_pred_min": 53.6853,
    "failure_location_confidence": 0.9972, "triggered": True, "key_feature_changes": {"h_rms": 2.3456},
    "error": None, "note": "快照序号应在 1 ~ 158 之间",
})


def test_names_with_digits_and_list_markers_are_not_numbers():
    text = "1. Bearing1_3（35Hz12kN）的 h_rms、h_band_0_1k_energy 升高\n2、剩余寿命 53.7 分钟\n- 3) 第 100 个快照"
    assert extract_numbers(text) == ["53.7", "100"]


def test_rounded_and_percent_values_are_grounded():
    text = "剩余寿命约 53.7 分钟（约 54 分钟），置信度 99.7%，水平 RMS 为 2.35 倍，第 100 个快照，范围 1~158"
    assert ungrounded_numbers(text, [TOOL_OUTPUT]) == []


def test_invented_or_derived_numbers_are_not_grounded():
    text = "剩余寿命约 0.9 小时（53.7 分钟），建议 24 小时内停机，置信度 99.5%"
    assert ungrounded_numbers(text, [TOOL_OUTPUT]) == ["0.9", "24", "99.5"]


def test_collect_numbers_parses_json_strings_and_skips_booleans():
    values = collect_numbers([TOOL_OUTPUT, {"flag": True, "x": float("nan")}])
    assert 53.6853 in values and 158.0 in values and 1.0 in values
    assert values.count(1.0) == 1  # True 不算数字（1 来自说明文字中的“1 ~ 158”）


def test_mentions_value():
    assert mentions_value("剩余寿命约 53.7 分钟", 53.6853, min_decimals=1)
    assert not mentions_value("剩余寿命约 54 分钟", 53.6853, min_decimals=1)
    assert mentions_value("剩余寿命约 54 分钟", 53.6853)
