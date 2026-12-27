"""诊断智能体的工具：注入假诊断服务，检查返回合法 JSON、数字取自诊断服务、默认取当前回放状态、不能查看之后的快照。"""

import json
import re

import pytest

from idam.agents.diagnosis_payload import TOOL_FLOAT_DECIMALS, curve_payload, diagnosis_payload, status_of
from idam.agents.diagnosis_tools import DiagnosisToolkit, ReplayContext

BEARINGS = ("Bearing1_1", "Bearing1_2", "Bearing1_3", "Bearing1_4", "Bearing1_5")


def strict_json(text: str) -> dict:
    def reject(value):
        raise ValueError(f"非法的 JSON 常量 {value}")
    return json.loads(text, parse_constant=reject)


def r(x: float) -> float:
    return round(x, TOOL_FLOAT_DECIMALS)


@pytest.fixture
def toolkit(fake_service):
    return DiagnosisToolkit(fake_service, ReplayContext("Bearing1_3", 100), BEARINGS, "within_bearing_time")


def test_diagnose_returns_the_service_numbers(toolkit, fake_service):
    out = strict_json(toolkit.diagnose())
    report = fake_service.diagnose("Bearing1_3", 100)
    assert (out["bearing_id"], out["snapshot_index"]) == ("Bearing1_3", 100)  # 默认取当前回放状态
    for name in ("anomaly_score", "anomaly_threshold", "failure_location_confidence", "rul_norm_pred",
                 "rul_pred_min", "rul_lower_min", "rul_upper_min"):
        assert out[name] == r(getattr(report, name)), name
    assert "life_progress" not in out  # 寿命进度可反推总寿命，不交给大模型
    for name in ("triggered", "is_anomalous", "consecutive_anomalies", "anomaly_start_index", "anomaly_duration_min",
                 "failure_location", "risk_level"):
        assert out[name] == getattr(report, name), name
    assert out["key_feature_changes"] == {f: r(c) for f, c in report.key_feature_changes.items()}
    assert out["matched_fault_frequencies"]["BPFO"]["peak_ratio"] == r(47.9072)
    assert out["failure_location_zh"] == "外圈" and out["risk_level_zh"] == "高" and out["status"] == "triggered"
    assert out["key_feature_labels_zh"]["h_rms"] == "水平 RMS"
    assert out["rules"]["n_consecutive"] == 3 and out["rules"]["reset_after_normal"] == 5


def test_diagnose_before_trigger_has_no_failure_location_or_rul(toolkit):
    out = strict_json(toolkit.diagnose(snapshot_index=20))
    assert out["triggered"] is False and out["status"] == "normal"
    for name in ("failure_location", "failure_location_zh", "failure_location_confidence", "rul_pred_min",
                 "rul_lower_min", "rul_upper_min"):
        assert out[name] is None
    assert "不给出失效部位与剩余寿命" in out["note"]
    assert strict_json(toolkit.diagnose(snapshot_index=12))["status"] == "watch"  # 单独异常的快照


def test_explicit_snapshot_cannot_go_beyond_the_replay(toolkit, fake_service):
    out = strict_json(toolkit.diagnose("Bearing1_3", 101))
    assert "1 ~ 100" in out["error"] and "158" not in out["error"]  # 只给出回放到的快照，不给出总寿命
    assert fake_service.calls == []  # 没有调用诊断服务
    assert "error" in strict_json(toolkit.diagnose(snapshot_index=0))


def test_other_bearings_need_an_index_and_must_be_test_bearings(toolkit):
    assert "snapshot_index" in strict_json(toolkit.diagnose("Bearing1_1"))["error"]
    out = strict_json(toolkit.diagnose("Bearing1_1", 50))
    assert (out["bearing_id"], out["snapshot_index"]) == ("Bearing1_1", 50)
    assert "不是可诊断的测试轴承" in strict_json(toolkit.diagnose("Bearing2_1", 5))["error"]
    error = strict_json(toolkit.diagnose("Bearing1_1", 500))["error"]
    assert "没有第 500 个快照" in error and "123" not in error  # Bearing1_1 总寿命 123 min


def test_tool_outputs_do_not_reveal_lifetime_or_ground_truth(toolkit):
    outputs = [toolkit.diagnose(), toolkit.anomaly_curve(recent=10), toolkit.evidence(), toolkit.list_bearings(),
               toolkit.diagnose("Bearing1_3", 159), toolkit.diagnose("Bearing1_3", 200)]
    for text in outputs:
        assert "life_progress" not in text and "lifetime" not in text and "true_" not in text
        # Bearing1_3 的总寿命 158 与第 100 个快照的真实剩余寿命 58 都不作为完整的数出现
        assert not re.search(r"(?<![\d.])(158|58)(?![\d.])", text), text


def test_service_errors_become_error_json(toolkit, fake_service, monkeypatch):
    def missing(*args):
        raise FileNotFoundError("缺少失效部位分类器 model.joblib")
    monkeypatch.setattr(fake_service, "diagnose", missing)
    assert strict_json(toolkit.diagnose()) == {"error": "缺少失效部位分类器 model.joblib"}


def test_other_service_errors_only_give_the_exception_type(toolkit, fake_service, monkeypatch):
    def broken(*args):
        raise ValueError("Bearing1_3 应有 1.csv ~ 158.csv 共 158 个快照，实际 157 个")
    monkeypatch.setattr(fake_service, "evidence", broken)
    error = strict_json(toolkit.evidence())["error"]
    assert "ValueError" in error and "158" not in error


def test_anomaly_curve_summary_matches_the_service_curve(toolkit, fake_service):
    out = strict_json(toolkit.anomaly_curve(recent=5))
    curve = fake_service.anomaly_curve("Bearing1_3", 100)
    assert out["bearing_id"] == "Bearing1_3" and out["n_snapshots"] == 100
    assert out["n_anomalous"] == int(curve["is_anomalous"].sum()) == 1 + (100 - 30 + 1)
    assert out["first_anomalous_index"] == 12 and out["trigger_indices"] == [32] and out["reset_indices"] == []
    assert out["anomaly_threshold"] == r(0.6018) and out["max_score"] == r(0.71234) and out["max_score_index"] == 12
    assert [p["snapshot_index"] for p in out["recent"]] == [96, 97, 98, 99, 100]
    assert out["recent"][-1]["consecutive_anomalies"] == 71 and out["currently_triggered"] is True
    assert len(strict_json(toolkit.anomaly_curve(recent=500))["recent"]) == 50


def test_curve_payload_lists_every_trigger_and_reset(fake_service):
    curve = fake_service.anomaly_curve("Bearing1_3", 10)
    curve["triggered"] = [False, True, True, False, False, True, True, True, False, False]
    out = curve_payload(curve, fake_service.settings)
    assert (out["trigger_indices"], out["reset_indices"]) == ([2, 6], [4, 9])


def test_evidence_returns_features_and_envelope_peaks(toolkit, fake_service):
    out = strict_json(toolkit.evidence())
    evidence = fake_service.evidence("Bearing1_3", 100)
    assert [c["feature"] for c in out["feature_changes"]] == ["h_rms", "v_rms", "h_kurtosis"]
    assert out["feature_changes"][0]["change"] == r(evidence.feature_changes[0].change)
    assert out["feature_changes"][0]["label_zh"] == "水平 RMS"
    assert out["fault_frequency_peaks"][0] | {} == {
        "name": "BPFO", "order": 1, "theoretical_hz": 107.91, "half_width_hz": 2.1582, "measured_hz": 108.5938,
        "peak_ratio": 47.9072, "channel": "h", "is_local_max": True,
    }
    assert list(out["matched_fault_frequencies"]) == ["BPFO"] and out["min_peak_ratio"] == 10.0


def test_list_bearings_shows_the_replay_state_but_no_ground_truth(toolkit):
    text = toolkit.list_bearings()
    out = strict_json(text)
    assert [b["bearing_id"] for b in out["test_bearings"]] == list(BEARINGS)
    assert out["current"] == {"bearing_id": "Bearing1_3", "snapshot_index": 100}
    assert [b["is_current"] for b in out["test_bearings"]].count(True) == 1
    assert "failure_location" not in text and "lifetime" not in text


def test_context_changes_are_picked_up(toolkit):
    toolkit.context.snapshot_index = 20
    assert strict_json(toolkit.diagnose())["snapshot_index"] == 20
    toolkit.context.bearing_id = "Bearing1_5"
    assert strict_json(toolkit.diagnose())["bearing_id"] == "Bearing1_5"


def test_langchain_tools_have_names_and_call_the_toolkit(toolkit):
    tools = {t.name: t for t in toolkit.tools()}
    assert set(tools) == {"diagnose_bearing", "get_anomaly_curve", "get_evidence", "list_test_bearings"}
    assert strict_json(tools["diagnose_bearing"].invoke({})) == strict_json(toolkit.diagnose())
    assert strict_json(tools["get_evidence"].invoke({"snapshot_index": 40}))["snapshot_index"] == 40
    assert len(strict_json(tools["get_anomaly_curve"].invoke({"recent": 3}))["recent"]) == 3
    assert strict_json(tools["list_test_bearings"].invoke({}))["split"] == "within_bearing_time"
    schema = tools["diagnose_bearing"].args_schema.model_json_schema()
    assert set(schema["properties"]) == {"bearing_id", "snapshot_index"}


def test_payload_status(fake_service):
    assert status_of(fake_service.diagnose("Bearing1_3", 5)) == "normal"
    assert status_of(fake_service.diagnose("Bearing1_3", 12)) == "watch"
    assert status_of(fake_service.diagnose("Bearing1_3", 31)) == "watch"     # 连续 2 个，未触发
    assert status_of(fake_service.diagnose("Bearing1_3", 32)) == "triggered"
    payload = diagnosis_payload(fake_service.diagnose("Bearing1_3", 32), fake_service.settings)
    assert payload["risk_level_zh"] == "中"
