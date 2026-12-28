"""核对大模型文字与诊断服务的输出（诊断报告文字校验、对话回答提示与验收检查共用）。"""

import json

import pytest

from idam.agents.grounding import (
    DEFAULT_RULES,
    KIND_CN_NUMBER,
    KIND_DURATION,
    KIND_LOCATION,
    KIND_NUMBER,
    KIND_RISK,
    KIND_RUL,
    KIND_STATUS,
    KIND_TIME,
    Facts,
    category_findings,
    check_text,
    collect_numbers,
    extract_numbers,
    mentions_integer,
    mentions_value,
    number_findings,
    risk_claims,
    rul_claims,
    ungrounded_numbers,
)

TOOL_OUTPUT = json.dumps({
    "bearing_id": "Bearing1_3", "condition": "35Hz12kN", "snapshot_index": 100, "rul_pred_min": 53.6853,
    "rul_lower_min": 18.5498, "rul_upper_min": 125.831,
    "failure_location_confidence": 0.9972, "triggered": True, "key_feature_changes": {"h_rms": 2.3456},
    "failure_location_probabilities": {"outer_race": 0.9972, "inner_race": 0.0011},
    "rules": {"n_consecutive": 3, "reset_after_normal": 5, "high_rul_norm": 0.1},
    "error": None, "note": "快照序号应在 1 ~ 158 之间",
})
TRIGGERED = Facts(True, "outer_race", "high", 53.6853)
NORMAL = Facts(False, None, "low", None)


def kinds(findings) -> set[str]:
    return {f.kind for f in findings}


def test_names_with_digits_and_list_markers_are_not_numbers():
    text = "1. Bearing1_3（35Hz12kN）的 h_rms、h_band_0_1k_energy 升高\n2、剩余寿命 53.7 分钟\n- 3) 第 100 个快照，置信度 99.7%"
    assert extract_numbers(text) == ["53.7", "100", "99.7%"]


def test_rounded_and_percent_values_are_grounded():
    text = "剩余寿命约 53.7 分钟（约 54 分钟），置信度 99.7%，内圈概率 0.1%，水平 RMS 为 2.35 倍，第 100 个快照，范围 1~158，阈值 10%"
    assert ungrounded_numbers(text, [TOOL_OUTPUT]) == []


def test_invented_or_derived_numbers_are_not_grounded():
    text = "剩余寿命约 0.9 小时（53.7 分钟），建议 24 小时内停机，置信度 99.5%"
    assert ungrounded_numbers(text, [TOOL_OUTPUT]) == ["0.9", "24", "99.5%"]


def test_percentages_only_match_fraction_fields():
    # 100 只是快照序号，不能当作“100%”的来源；0.9972 四舍五入到整数是 100，但“100%”要求 1 位小数后仍为 100.0%
    assert ungrounded_numbers("置信度 100%", [TOOL_OUTPUT]) == ["100%"]
    assert ungrounded_numbers("剩余寿命为已运行时间的 5%", [TOOL_OUTPUT]) == ["5%"]   # reset_after_normal 不是比例
    assert ungrounded_numbers("置信度 99.7%，置信度 0.9972", [TOOL_OUTPUT]) == []
    assert ungrounded_numbers("置信度 100%", [{"failure_location_confidence": 0.99971}]) == []
    assert ungrounded_numbers("偏差 2%", ["相对容差为 2%"]) == []                         # 来源文字中的百分数


def test_collect_numbers_parses_json_strings_and_skips_booleans():
    numbers = collect_numbers([TOOL_OUTPUT, {"flag": True, "x": float("nan")}])
    assert 53.6853 in numbers.values and 158.0 in numbers.values and 1.0 in numbers.values
    assert numbers.values.count(1.0) == 1  # True 不算数字（1 来自说明文字中的“1 ~ 158”）
    assert sorted(numbers.fractions) == [0.0011, 0.1, 0.9972, 0.9972]  # 置信度、各类概率与 high_rul_norm


@pytest.mark.parametrize("text", ["剩余寿命约 1 小时", "剩余寿命约 2 小时", "建议 48 小时内停机", "3 天内更换", "约 1.5h 后复查",
                                  "1 个半小时", "每天巡检一次", "数小时内"])
def test_durations_in_other_units_are_rejected_even_if_the_number_has_a_source(text):
    findings = number_findings(text, [TOOL_OUTPUT])
    assert KIND_DURATION in kinds(findings), text


@pytest.mark.parametrize("text", ["两小时内停机", "十分钟后复查", "增加了三倍", "置信度百分之九十九", "一个月内更换"])
def test_chinese_numerals_used_as_quantities_are_rejected(text):
    assert KIND_CN_NUMBER in kinds(number_findings(text, [TOOL_OUTPUT])), text


def test_minutes_hertz_and_ordinals_are_fine():
    text = "剩余寿命约 53.7 分钟，BPFO 二倍频在 2 倍频处，107.91 Hz 处的峰值，第一个异常快照，每分钟一个快照"
    assert [f for f in number_findings(text, [TOOL_OUTPUT, "107.91"]) if f.kind != KIND_NUMBER] == []


def test_upper_bound_presented_as_the_estimate_is_rejected():
    assert rul_claims("剩余寿命估计 125.8 分钟（区间 18.5~125.8 分钟）") == ["125.8"]
    findings = category_findings("剩余寿命估计 125.8 分钟。", [TRIGGERED])
    assert kinds(findings) == {KIND_RUL}
    assert category_findings("剩余寿命估计：**约 53.7 分钟**（区间 18.5 ~ 125.8 分钟）", [TRIGGERED]) == []
    assert category_findings("还能运行约 54 分钟", [TRIGGERED]) == []


def test_triggered_report_contradicting_the_service_is_rejected():
    findings = category_findings("失效部位为内圈而非外圈，风险等级为低，设备正常。", [TRIGGERED])
    assert kinds(findings) == {KIND_LOCATION, KIND_RISK, KIND_STATUS}
    by_kind = {f.kind: f for f in findings}
    assert by_kind[KIND_LOCATION].items == ("内圈",) and by_kind[KIND_RISK].items == ("低",)
    assert "内圈" not in by_kind[KIND_LOCATION].label  # label 可写进报告，不含具体名称


def test_normal_report_claiming_a_trigger_is_rejected():
    findings = category_findings("已触发预测，请立即停机。", [NORMAL])
    assert kinds(findings) == {KIND_STATUS}
    assert kinds(category_findings("失效部位为外圈，剩余寿命约 53.7 分钟。", [NORMAL])) == {KIND_LOCATION, KIND_RUL, KIND_STATUS}
    assert kinds(category_findings("可能是早期复合故障。", [NORMAL])) == {KIND_LOCATION}


def test_negated_or_conditional_claims_are_not_contradictions():
    assert category_findings("设备运行正常，尚未触发预测，无需停机，风险等级低。", [NORMAL]) == []
    assert category_findings("若出现连续 3 个异常快照，再安排停机检查。", [NORMAL]) == []
    assert category_findings("设备并非处于低风险，风险等级为高；缩短巡检间隔以降低风险。", [TRIGGERED]) == []
    assert category_findings("异常分数没有回到正常水平，已触发预测，报告中风险等级为高。", [TRIGGERED]) == []


def test_risk_claims():
    assert risk_claims("风险等级：高") == ["high"]
    assert risk_claims("属于中风险，其中风险等级的规则") == ["medium"]
    assert risk_claims("风险较低") == ["low"]
    assert risk_claims("不是高风险") == []


def test_any_matching_facts_or_allowed_locations_are_accepted():
    other = Facts(True, "cage", "medium", 12.3)
    text = "Bearing1_4 失效部位为保持架，风险中；Bearing1_3 为外圈，风险高。"
    assert category_findings(text, [TRIGGERED, other]) == []
    assert kinds(category_findings(text, [TRIGGERED])) == {KIND_LOCATION, KIND_RISK}
    # 问题中提到的失效部位可以出现在回答中（如说明尚未触发、不判断是不是外圈）
    assert category_findings("尚未触发预测，不判断是否为外圈。", [NORMAL], allowed_locations=["outer_race"]) == []
    assert category_findings("任何内容", []) == []  # 没有诊断结论时不检查类别


def test_check_text_combines_numbers_and_categories():
    findings = check_text("剩余寿命约 2 小时，置信度 100%，风险低。", [TOOL_OUTPUT], [TRIGGERED])
    assert kinds(findings) == {KIND_DURATION, KIND_NUMBER, KIND_RISK}
    assert all(f.describe().startswith(f.label) for f in findings)


def test_mentions_value_and_integer():
    assert mentions_value("剩余寿命约 53.7 分钟", 53.6853, min_decimals=1)
    assert not mentions_value("剩余寿命约 54 分钟", 53.6853, min_decimals=1)
    assert mentions_value("剩余寿命约 54 分钟", 53.6853)
    assert not mentions_value("置信度 99.7%", 0.9972)                     # 百分数不与原值比较
    assert mentions_value("置信度 99.7%", 0.9972, 1, percent=True)
    assert mentions_value("置信度 0.9972", 0.9972, 1, percent=True)
    assert mentions_integer("第 64 个快照", 64)
    assert not mentions_integer("第 164 个快照，6.4 倍，64%", 64)


def test_number_rules_can_be_extended_without_changing_the_default():
    """质检智能体用 NumberRules.extend 增加不算数字的名称与比例键名、关掉时长检查；诊断智能体的默认规则不变。"""
    import re

    rules = DEFAULT_RULES.extend(ignored=(re.compile(r"YOLO\d+"),), fraction_key_parts=("share",), check_durations=False)
    source = [{"main_defect_share": 0.6}, "2"]
    assert ungrounded_numbers("YOLO11 检出的划痕占 60%", source, rules) == []
    assert ungrounded_numbers("YOLO11 检出的划痕占 60%", source) == ["11", "60%"]
    assert kinds(number_findings("约 2 小时", source, rules)) == set()
    assert kinds(number_findings("约 2 小时", source)) == {KIND_DURATION}
    assert kinds(number_findings("约两小时", source, rules)) == {KIND_CN_NUMBER}   # 汉字数量仍然拒绝
    assert DEFAULT_RULES.check_durations and "share" not in DEFAULT_RULES.fraction_key_parts


def test_timestamp_and_sourced_duration_rules_are_opt_in():
    """质检智能体打开的两项：时间戳整体核对、时长须有来源。默认规则（诊断智能体）都关闭，extend 保留其他设置。"""
    rules = DEFAULT_RULES.extend(timestamps=True, minute_key_parts=("minute",))
    assert rules.ignored == DEFAULT_RULES.ignored and rules.check_durations and rules.check_chinese_numbers
    assert not DEFAULT_RULES.timestamps and DEFAULT_RULES.minute_key_parts is None
    source = ['{"time": "2026-12-28 08:30:00", "bucket_minutes": 10}', "过去 2 小时"]
    assert number_findings("08:30 之后每 10 分钟", source, rules) == []
    assert kinds(number_findings("30 件，08:31", source, rules)) == {KIND_NUMBER, KIND_TIME}   # 30 只出现在时间戳中
    assert number_findings("30 件，08:30", source) == []                                       # 默认规则：照旧算来源
    assert kinds(number_findings("过去 2 小时、3 天", source, rules)) == {KIND_NUMBER, KIND_DURATION}
    assert [f.items for f in number_findings("过去 2 小时、3 天", source, rules) if f.kind == KIND_DURATION] == [("3 天",)]
