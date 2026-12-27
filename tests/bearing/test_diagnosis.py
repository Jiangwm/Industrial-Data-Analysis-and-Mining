"""S2 诊断服务：注入假模型与合成快照，检查触发规则、未触发时不预测、异常起始、触发后的复位与重新触发、风险等级、
剩余寿命换算、包络谱命中故障特征频率（含相对频率容差与 FTF 倍频提示）与返回字段。不依赖本地数据集、GPU 与大模型。"""

from dataclasses import asdict
import json

import numpy as np
import pandas as pd
import pytest

from idam.bearing.classifier import probability_frame
from idam.bearing.diagnosis import (
    FIELD_LABELS_ZH,
    REPORT_FIELDS,
    AnomalyDetector,
    DiagnosisService,
    DiagnosisSettings,
    EnvelopeSettings,
    RiskRules,
    fault_frequency_peaks,
    match_fault_frequencies,
    risk_level,
    trigger_starts,
    trigger_transitions,
    true_runs,
)
from idam.bearing.metadata import CONDITIONS, FAILURE_LOCATIONS, FS, SNAPSHOT_SAMPLES, fault_frequencies
from idam.bearing.preprocessing import compute_health_baselines
from idam.bearing.rul import RulPredictor
from idam.config import load_config

BEARING = "Bearing1_5"  # 52 个快照，前 10% 为第 1~5 个
LIFETIME = 52
N = 256  # 合成快照的点数（同 tests/conftest.py）


def noise(i: int):
    x = np.random.default_rng(i).normal(size=(2, N))
    return x[0], x[1]


# ---------- 假模型 ----------


class FakeDetector:
    """anomalous 中的快照异常分数为 0.9，其余为 0.1，阈值 0.5。"""

    threshold = 0.5

    def __init__(self, anomalous):
        self.anomalous = set(anomalous)

    def score(self, table, baselines):
        return np.where(table["snapshot_index"].isin(self.anomalous), 0.9, 0.1)


class FakeClassifier:
    """总是以 0.7 的概率判为内圈，记录每次收到的快照序号。"""

    def __init__(self):
        self.calls = []

    def predict(self, table, baselines=None):
        self.calls.append(table["snapshot_index"].tolist())
        proba = np.tile([0.1, 0.7, 0.1, 0.1], (len(table), 1))
        return probability_frame(proba, FAILURE_LOCATIONS, table.index)


class FakeRul:
    """直接给出剩余寿命预测表：归一化剩余寿命 y_hat，分钟数取已运行时间的若干倍。"""

    def __init__(self, y_hat: float = 0.5):
        self.y_hat = y_hat
        self.calls = []

    def predict(self, table, baselines=None):
        self.calls.append(table["snapshot_index"].tolist())
        k = table["snapshot_index"].to_numpy(dtype=float)
        return pd.DataFrame({
            "rul_norm_pred": self.y_hat, "rul_pred_min": k, "rul_lower_min": 0.5 * k, "rul_upper_min": 2 * k,
        }, index=table.index)


class _Constant:
    def __init__(self, value: float):
        self.value = value

    def predict(self, x):
        return np.full(len(x), self.value)


class ConstantForest(_Constant):
    """像随机森林一样有 estimators_：三棵树分别预测 ŷ − 0.1、ŷ、ŷ + 0.1。"""

    def __init__(self, value: float):
        super().__init__(value)
        self.estimators_ = [_Constant(value - 0.1), _Constant(value), _Constant(value + 0.1)]


class ZeroPreprocessor:
    def transform(self, table, baselines=None):
        return np.zeros((len(table), 1))


class FakeLoader:
    def __init__(self, baselines, detector, classifier, rul):
        self._baselines, self.detector, self.classifier_model, self.rul = baselines, detector, classifier, rul
        self.rul_requests = []

    def baselines(self):
        return self._baselines

    def anomaly_detector(self, bearing_id):
        return self.detector

    def classifier(self):
        return self.classifier_model

    def rul_predictor(self, bearing_id):
        self.rul_requests.append(bearing_id)
        return self.rul


@pytest.fixture
def bearing(data_root, write_bearing):
    write_bearing(BEARING, signal=noise)
    return data_root


@pytest.fixture
def make_service(bearing):
    baselines = compute_health_baselines(bearing, [BEARING])

    def make(anomalous=(), rul=None, settings=DiagnosisSettings()):
        loader = FakeLoader(baselines, FakeDetector(anomalous), FakeClassifier(), rul or FakeRul())
        return DiagnosisService(bearing, loader, settings), loader

    return make


# ---------- 触发规则 ----------


def test_prediction_triggers_only_after_three_consecutive_anomalies(make_service):
    service, loader = make_service(anomalous={10, 11, 12})

    before = [service.diagnose(BEARING, k) for k in range(1, 12)]
    assert not any(r.triggered for r in before)
    assert [r.consecutive_anomalies for r in before[-3:]] == [0, 1, 2]
    assert loader.classifier_model.calls == [] and loader.rul.calls == []

    report = service.diagnose(BEARING, 12)
    assert report.triggered and report.is_anomalous and report.consecutive_anomalies == 3
    assert (report.anomaly_start_index, report.anomaly_duration_min) == (10, 3)
    assert report.failure_location == "inner_race" and report.failure_location_confidence == pytest.approx(0.7)
    assert report.failure_location_probabilities == pytest.approx({"outer_race": 0.1, "inner_race": 0.7, "cage": 0.1, "compound": 0.1})
    assert report.rul_pred_min == pytest.approx(12) and (report.rul_lower_min, report.rul_upper_min) == pytest.approx((6, 24))
    # 只预测当前快照；剩余寿命模型按轴承取
    assert loader.classifier_model.calls == [[12]] and loader.rul.calls == [[12]]
    assert loader.rul_requests == [BEARING]


def test_without_trigger_no_failure_location_or_rul_is_returned(make_service):
    service, loader = make_service(anomalous={5, 6})  # 只有 2 个连续异常

    report = service.diagnose(BEARING, 6)

    assert report.is_anomalous and report.consecutive_anomalies == 2 and not report.triggered
    assert report.anomaly_start_index is None and report.anomaly_duration_min is None
    for name in ("failure_location", "failure_location_confidence", "failure_location_probabilities",
                 "rul_norm_pred", "rul_pred_min", "rul_lower_min", "rul_upper_min"):
        assert getattr(report, name) is None, name
    assert report.risk_level == "low"
    # 异常检测结果与诊断依据照常给出
    assert report.anomaly_score == pytest.approx(0.9) and report.anomaly_threshold == 0.5
    assert set(report.key_feature_changes) == set(DiagnosisSettings().key_features)
    assert loader.classifier_model.calls == [] and loader.rul.calls == []
    assert loader.rul_requests == []


def test_anomaly_start_is_the_first_snapshot_of_the_triggering_run(make_service):
    # 2 个异常、1 个正常、再 3 个异常：起点为后一段的第一个快照
    service, _ = make_service(anomalous={5, 6, 8, 9, 10})

    assert not service.diagnose(BEARING, 9).triggered
    report = service.diagnose(BEARING, 10)
    assert report.triggered
    assert (report.anomaly_start_index, report.anomaly_duration_min) == (8, 3)


def test_trigger_resets_after_enough_normal_snapshots_and_retriggers_on_a_new_run(make_service):
    # 第 5~7 个异常触发；第 8~12 个连续 5 个正常时复位；第 20~22 个再次连续异常时重新触发
    service, loader = make_service(anomalous={5, 6, 7, 20, 21, 22}, settings=DiagnosisSettings(reset_after_normal=5))

    held = service.diagnose(BEARING, 11)  # 只有 4 个正常快照，仍处于触发状态
    assert not held.is_anomalous and held.consecutive_anomalies == 0
    assert held.triggered and (held.anomaly_start_index, held.anomaly_duration_min) == (5, 7)
    assert held.failure_location == "inner_race" and held.rul_pred_min == pytest.approx(11)

    reset = service.diagnose(BEARING, 12)
    assert not reset.triggered
    assert reset.anomaly_start_index is None and reset.anomaly_duration_min is None
    for name in ("failure_location", "failure_location_confidence", "failure_location_probabilities",
                 "rul_norm_pred", "rul_pred_min", "rul_lower_min", "rul_upper_min"):
        assert getattr(reset, name) is None, name
    assert reset.risk_level == "low"
    assert not service.diagnose(BEARING, 21).triggered  # 复位后只有 2 个连续异常

    again = service.diagnose(BEARING, 22)
    assert again.triggered and again.consecutive_anomalies == 3
    assert (again.anomaly_start_index, again.anomaly_duration_min) == (20, 3)  # 起点为新的一段，持续时间从它算起
    # 复位后的快照不调用分类器与回归器
    assert loader.classifier_model.calls == [[11], [22]] and loader.rul.calls == [[11], [22]]

    curve = service.anomaly_curve(BEARING, 25)
    assert curve["triggered"].tolist() == [7 <= k <= 11 or k >= 22 for k in range(1, 26)]


def test_fewer_normal_snapshots_than_reset_after_normal_keep_the_trigger(make_service):
    # 第 8~11 个只有 4 个正常，少于 5：不复位，之后新的异常段也不改变起点
    service, _ = make_service(anomalous={5, 6, 7, 12, 13}, settings=DiagnosisSettings(reset_after_normal=5))

    assert all(service.diagnose(BEARING, k).triggered for k in range(7, 18))
    later = service.diagnose(BEARING, 13)
    assert (later.anomaly_start_index, later.anomaly_duration_min, later.consecutive_anomalies) == (5, 9, 2)
    assert not service.diagnose(BEARING, 18).triggered  # 第 14~18 个连续 5 个正常

    never, _ = make_service(anomalous={5, 6, 7}, settings=DiagnosisSettings(reset_after_normal=0))  # 0：从不复位
    last = never.diagnose(BEARING, LIFETIME)
    assert last.triggered and (last.anomaly_start_index, last.anomaly_duration_min) == (5, LIFETIME - 4)


def test_trigger_starts_rule():
    T, F = True, False
    assert trigger_starts([T, T, T, F, T, F, F, T, T, T], 3, reset_after_normal=2) == [
        None, None, 0, 0, 0, 0, None, None, None, 7]
    assert trigger_starts([T, T, T, F, F, F, T, T, T], 3) == [None, None, 0, 0, 0, 0, 0, 0, 0]  # 默认从不复位
    assert trigger_starts([T, T, F, T, T, T], 3, reset_after_normal=1) == [None, None, None, None, None, 3]
    with pytest.raises(ValueError):
        trigger_starts([T], 0)
    with pytest.raises(ValueError):
        DiagnosisSettings(reset_after_normal=-1)


def test_trigger_transitions_and_runs():
    T, F = True, False
    triggers, resets = trigger_transitions([F, T, T, F, T, T])
    assert triggers.tolist() == [F, T, F, F, T, F] and resets.tolist() == [F, F, F, T, F, F]
    triggers, resets = trigger_transitions([T, F])  # 第一个位置之前视为未触发
    assert triggers.tolist() == [T, F] and resets.tolist() == [F, T]
    assert true_runs([F, T, T, F, T]) == [(1, 2), (4, 4)]
    assert true_runs([T, T]) == [(0, 1)] and true_runs([F, F]) == [] and true_runs([]) == []


def test_anomaly_curve_marks_scores_runs_and_trigger(make_service):
    service, _ = make_service(anomalous={5, 6, 8, 9, 10})

    curve = service.anomaly_curve(BEARING, 12)

    assert curve["snapshot_index"].tolist() == list(range(1, 13))
    assert curve["life_progress"].iloc[-1] == pytest.approx(12 / LIFETIME)
    assert curve["is_anomalous"].tolist() == [k in {5, 6, 8, 9, 10} for k in range(1, 13)]
    assert curve["consecutive_anomalies"].tolist() == [0, 0, 0, 0, 1, 2, 0, 1, 2, 3, 0, 0]
    assert curve["triggered"].tolist() == [k >= 10 for k in range(1, 13)]
    assert (curve["anomaly_threshold"] == 0.5).all()


def test_result_depends_only_on_snapshots_up_to_k(make_service):
    service, _ = make_service(anomalous={8, 9, 10})
    service.diagnose(BEARING, 30)  # 先看过更晚的快照
    fresh, _ = make_service(anomalous={8, 9, 10})

    assert service.diagnose(BEARING, 9).to_dict() == fresh.diagnose(BEARING, 9).to_dict()
    assert not service.diagnose(BEARING, 9).triggered
    pd.testing.assert_frame_equal(service.anomaly_curve(BEARING, 9), fresh.anomaly_curve(BEARING, 9))


def test_each_snapshot_file_is_read_only_at_its_own_step(make_service, bearing):
    # 在线回放：每诊断完一个快照，就把它的文件改写成幅值大 100 倍的信号。之后的查询若重新读取更早的快照，
    # 关键特征倍数会随之改变
    service, _ = make_service(anomalous=set(range(30, 53)))
    bearing_dir = bearing / "35Hz12kN" / BEARING
    reports, evidence = {}, {}

    for k in range(1, LIFETIME + 1):
        reports[k] = service.diagnose(BEARING, k).to_dict()
        evidence[k] = service.evidence(BEARING, k).to_dict()
        h, v = noise(k)
        np.savetxt(bearing_dir / f"{k}.csv", 100 * np.column_stack([h, v]), delimiter=",",
                   header="Horizontal_vibration_signals,Vertical_vibration_signals", comments="")

    for k in (1, 10, 30, LIFETIME):
        assert service.diagnose(BEARING, k).to_dict() == reports[k]
        assert service.evidence(BEARING, k).to_dict() == evidence[k]
    assert len(service.anomaly_curve(BEARING, LIFETIME)) == LIFETIME
    fresh, _ = make_service(anomalous=set(range(30, 53)))  # 新的服务读到改写后的文件，结果不同
    assert fresh.diagnose(BEARING, 10).key_feature_changes != reports[10]["key_feature_changes"]


def test_snapshot_index_out_of_range_is_rejected(make_service):
    service, _ = make_service()
    for k in (0, LIFETIME + 1):
        with pytest.raises(ValueError, match="1 ~ 52"):
            service.diagnose(BEARING, k)


# ---------- 风险等级 ----------


@pytest.mark.parametrize(("triggered", "rul_norm", "duration", "expected"), [
    (False, None, None, "low"),
    (False, 0.01, 100, "low"),      # 未触发时总是低
    (True, 0.50, 3, "medium"),
    (True, None, 3, "medium"),
    (True, 0.11, 29, "medium"),
    (True, 0.10, 3, "high"),        # 归一化剩余寿命 ≤ 0.10
    (True, 0.50, 30, "high"),       # 异常持续 ≥ 30 min
])
def test_risk_level_rules(triggered, rul_norm, duration, expected):
    assert risk_level(triggered, rul_norm, duration, RiskRules(high_rul_norm=0.10, high_duration_min=30)) == expected


def test_project_config_sets_the_documented_rules():
    settings = DiagnosisSettings.from_config(load_config("configs/bearing.toml")["diagnosis"])

    assert (settings.n_consecutive, settings.reset_after_normal) == (3, 5)
    assert settings == DiagnosisSettings.from_config({})  # 配置值与默认值相同
    assert settings.risk == RiskRules(high_rul_norm=0.10, high_duration_min=30)
    assert settings.envelope == EnvelopeSettings(
        tolerance_hz=2.0, rel_tolerance=0.02, harmonics=2, max_freq=600.0, min_peak_ratio=10.0,
    )


def test_service_applies_configured_risk_rules(make_service):
    always = set(range(1, LIFETIME + 1))  # 每个快照都异常，触发后不复位
    default, _ = make_service(anomalous=always, rul=FakeRul(y_hat=0.15))
    strict, _ = make_service(anomalous=always, rul=FakeRul(y_hat=0.15),
                             settings=DiagnosisSettings.from_config({"risk": {"high_rul_norm": 0.2, "high_duration_min": 10}}))

    assert [default.diagnose(BEARING, k).risk_level for k in (2, 3, 29, 30)] == ["low", "medium", "medium", "high"]
    assert [strict.diagnose(BEARING, k).risk_level for k in (2, 3)] == ["low", "high"]


# ---------- 剩余寿命换算 ----------


@pytest.mark.parametrize(("y_hat", "expected_norm", "factor"), [(0.5, 0.5, 1.0), (1.2, 0.99, 99.0)])
def test_service_converts_normalized_rul_to_minutes_with_clip(make_service, y_hat, expected_norm, factor):
    # 真实的 RulPredictor（预处理器与森林为假）：剩余寿命 = ŷ/(1−ŷ)·Pₜ，ŷ 截断到 0.99，Pₜ 为快照序号
    predictor = RulPredictor("fake", ZeroPreprocessor(), ConstantForest(y_hat))
    service, _ = make_service(anomalous=set(range(1, LIFETIME + 1)), rul=predictor)

    for k in (3, 40):
        report = service.diagnose(BEARING, k)
        assert report.rul_norm_pred == pytest.approx(expected_norm)
        assert report.rul_pred_min == pytest.approx(factor * k)
        assert report.rul_lower_min <= report.rul_pred_min <= report.rul_upper_min


# ---------- 包络谱命中故障特征频率 ----------


def impulse_train(fault_hz: float, n: int = SNAPSHOT_SAMPLES, seed: int = 0) -> np.ndarray:
    """每隔 1/fault_hz 秒一次冲击，每次冲击激起 3 kHz 的衰减共振，叠加白噪声；采样率 25.6 kHz。"""
    response = np.exp(-800 * np.arange(160) / FS) * np.sin(2 * np.pi * 3000 * np.arange(160) / FS)
    x = np.random.default_rng(seed).normal(scale=0.05, size=n)
    for start in np.round(np.arange(0, n / FS, 1 / fault_hz) * FS).astype(int):
        part = response[: n - start]
        x[start: start + len(part)] += part
    return x


@pytest.mark.parametrize("fault", ["BPFO", "BPFI", "BSF"])
def test_periodic_impulses_match_their_fault_frequency_only(fault):
    freqs = fault_frequencies(CONDITIONS["35Hz12kN"].shaft_freq)
    signal = np.column_stack([impulse_train(freqs[fault]), np.random.default_rng(1).normal(scale=0.05, size=SNAPSHOT_SAMPLES)])

    peaks = fault_frequency_peaks(signal, freqs, FS, EnvelopeSettings())
    matched = match_fault_frequencies(peaks, min_peak_ratio=10.0)

    assert list(matched) == [fault]
    hit = matched[fault]
    assert hit.channel == "h" and hit.peak_ratio >= 10
    assert hit.theoretical_hz == pytest.approx(freqs[fault])
    assert abs(hit.measured_hz - freqs[fault]) <= FS / SNAPSHOT_SAMPLES
    assert hit.second_harmonic_ratio >= 10
    assert hit.possibly_harmonic_of is None and hit.harmonic_order is None
    assert len(peaks) == 8 and {(p.name, p.order) for p in peaks} == {(n, k) for n in freqs for k in (1, 2)}
    if fault == "BSF":
        # 3×BSF（216.99 Hz）落在 2×BPFO（215.81 ± 4.3 Hz）的窗口内：只看基频，才不会误判为外圈
        second_bpfo = next(p for p in peaks if (p.name, p.order) == ("BPFO", 2))
        assert second_bpfo.peak_ratio >= 10 and "BPFO" not in matched


@pytest.mark.parametrize("condition", sorted(CONDITIONS))
def test_bpfi_measured_above_theory_still_matches_bpfi(condition):
    # 3.3 节：实测故障频率比理论值高约 0.6%~1.4%。按 +1.4% 的 BPFI（172/184/197 Hz → 174.5/187.0/199.4 Hz）冲击，
    # 偏差 2.4~2.8 Hz 超出固定的 ±2 Hz，但在 ±2% 的窗口内
    freqs = fault_frequencies(CONDITIONS[condition].shaft_freq)
    shifted = 1.014 * freqs["BPFI"]
    signal = np.column_stack([impulse_train(shifted), np.random.default_rng(1).normal(scale=0.05, size=SNAPSHOT_SAMPLES)])

    matched = match_fault_frequencies(fault_frequency_peaks(signal, freqs, FS, EnvelopeSettings()), min_peak_ratio=10.0)

    assert list(matched) == ["BPFI"]
    assert matched["BPFI"].measured_hz == pytest.approx(shifted, abs=FS / SNAPSHOT_SAMPLES)
    assert shifted - freqs["BPFI"] > 2.0
    fixed = EnvelopeSettings(rel_tolerance=0.0)  # 只用固定的 ±2 Hz 时，峰在窗口外，窗口边缘不是局部极大值
    assert "BPFI" not in match_fault_frequencies(fault_frequency_peaks(signal, freqs, FS, fixed), min_peak_ratio=10.0)


def test_cage_impulses_mark_the_bpfo_match_as_a_possible_ftf_harmonic():
    # 本试验轴承 BPFO = 8 × FTF：保持架（FTF）冲击序列的第 8 倍频正好落在 BPFO 上
    freqs = fault_frequencies(CONDITIONS["35Hz12kN"].shaft_freq)
    assert freqs["BPFO"] == pytest.approx(8 * freqs["FTF"])
    signal = np.column_stack([impulse_train(freqs["FTF"]), np.random.default_rng(1).normal(scale=0.05, size=SNAPSHOT_SAMPLES)])

    matched = match_fault_frequencies(fault_frequency_peaks(signal, freqs, FS, EnvelopeSettings()), min_peak_ratio=10.0)

    assert {"FTF", "BPFO"} <= set(matched) and "BSF" not in matched
    assert matched["FTF"].possibly_harmonic_of is None
    assert (matched["BPFO"].possibly_harmonic_of, matched["BPFO"].harmonic_order) == ("FTF", 8)
    assert all(m.possibly_harmonic_of == "FTF" for name, m in matched.items() if name != "FTF")
    data = json.loads(json.dumps({name: asdict(m) for name, m in matched.items()}, allow_nan=False))
    assert data["BPFO"]["possibly_harmonic_of"] == "FTF"


def test_noise_matches_no_fault_frequency():
    freqs = fault_frequencies(CONDITIONS["35Hz12kN"].shaft_freq)
    signal = np.random.default_rng(2).normal(size=(SNAPSHOT_SAMPLES, 2))

    assert match_fault_frequencies(fault_frequency_peaks(signal, freqs, FS), min_peak_ratio=10.0) == {}


def test_service_reports_the_matched_fault_frequency_of_a_snapshot(data_root, write_bearing):
    bpfo = fault_frequencies(CONDITIONS["35Hz12kN"].shaft_freq)["BPFO"]

    def signal(i: int):
        if i == 40:  # 只有这个快照是全长的外圈冲击信号
            return impulse_train(bpfo), np.random.default_rng(i).normal(scale=0.05, size=SNAPSHOT_SAMPLES)
        return noise(i)

    write_bearing(BEARING, signal=signal)
    loader = FakeLoader(compute_health_baselines(data_root, [BEARING]), FakeDetector({38, 39, 40}), FakeClassifier(), FakeRul())
    service = DiagnosisService(data_root, loader)

    report = service.diagnose(BEARING, 40)
    evidence = service.evidence(BEARING, 40)

    assert list(report.matched_fault_frequencies) == ["BPFO"]
    assert report.matched_fault_frequencies["BPFO"].measured_hz == pytest.approx(bpfo, abs=FS / SNAPSHOT_SAMPLES)
    assert evidence.matched_fault_frequencies == report.matched_fault_frequencies
    assert service.diagnose(BEARING, 39).matched_fault_frequencies == {}
    assert [c.feature for c in evidence.feature_changes] == list(DiagnosisSettings().key_features)
    rms = next(c for c in evidence.feature_changes if c.feature == "h_rms")
    assert rms.kind == "ratio" and rms.change == pytest.approx(rms.value / rms.baseline)


# ---------- 返回字段 ----------


REQUIRED_FIELDS = (
    "bearing_id", "condition", "life_progress", "is_anomalous", "anomaly_start_index", "anomaly_score",
    "failure_location", "failure_location_confidence", "rul_pred_min", "rul_lower_min", "rul_upper_min",
    "key_feature_changes", "matched_fault_frequencies", "risk_level",
)


@pytest.mark.parametrize("snapshot_index", [5, 30])  # 未触发、已触发
def test_to_dict_is_json_serializable_and_has_all_fields(make_service, snapshot_index):
    service, _ = make_service(anomalous=set(range(20, 53)))
    report = service.diagnose(BEARING, snapshot_index)

    data = json.loads(json.dumps(report.to_dict(), allow_nan=False))

    assert tuple(data) == REPORT_FIELDS and set(REQUIRED_FIELDS) <= set(data)
    assert set(FIELD_LABELS_ZH) == set(REPORT_FIELDS)
    assert (data["bearing_id"], data["condition"], data["snapshot_index"]) == (BEARING, "35Hz12kN", snapshot_index)
    assert data["life_progress"] == pytest.approx(snapshot_index / LIFETIME)
    assert data["triggered"] is (snapshot_index == 30)
    assert all(isinstance(v, float) for v in data["key_feature_changes"].values())
    json.dumps(service.evidence(BEARING, snapshot_index).to_dict(), allow_nan=False)


# ---------- 异常检测模型 ----------


def health_table(bearings: dict[str, float], n: int, rng, scale: float = 1.0) -> pd.DataFrame:
    """各轴承的特征在自己的量级 level 附近小幅波动；scale > 1 模拟退化后整体放大。"""
    rows = []
    for bearing_id, level in bearings.items():
        for i in range(1, n + 1):
            rows.append({"bearing_id": bearing_id, "snapshot_index": i,
                         **{f: level * scale * (1 + rng.normal(scale=0.05)) for f in ("h_rms", "v_rms", "h_kurtosis")}})
    return pd.DataFrame(rows)


def test_anomaly_detector_threshold_and_degraded_snapshots():
    rng = np.random.default_rng(0)
    levels = {"Bearing1_1": 1.0, "Bearing1_2": 3.0, "Bearing1_3": 0.5}
    baselines = pd.DataFrame({f: levels for f in ("h_rms", "v_rms", "h_kurtosis")})
    train = health_table(levels, 20, rng)
    detector = AnomalyDetector(features=("h_rms", "v_rms", "h_kurtosis"), threshold_quantile=0.99, n_estimators=100, random_state=0)

    detector.fit(train, baselines)

    train_scores = detector.score(train, baselines)
    assert detector.threshold == pytest.approx(np.quantile(train_scores, 0.99))
    assert (train_scores > detector.threshold).sum() == 1
    assert detector.train_bearings == tuple(levels) and detector.n_train == 60
    # 新轴承：量级不同，但相对自己健康基线的变化与训练轴承相同
    new_baseline = pd.DataFrame({f: {"Bearing1_4": 10.0} for f in ("h_rms", "v_rms", "h_kurtosis")})
    degraded = health_table({"Bearing1_4": 10.0}, 10, rng, scale=3.0)
    assert (detector.score(degraded, new_baseline) > detector.threshold).all()
    at_baseline = pd.DataFrame([{"bearing_id": "Bearing1_4", "h_rms": 10.0, "v_rms": 10.0, "h_kurtosis": 10.0}])
    assert detector.score(at_baseline, new_baseline)[0] < detector.threshold


def test_anomaly_detector_reloads_with_identical_scores(tmp_path):
    rng = np.random.default_rng(0)
    levels = {"Bearing1_1": 1.0, "Bearing1_2": 2.0}
    baselines = pd.DataFrame({f: levels for f in ("h_rms", "v_rms", "h_kurtosis")})
    train = health_table(levels, 15, rng)
    detector = AnomalyDetector(features=("h_rms", "v_rms"), n_estimators=50, random_state=0).fit(train, baselines)

    loaded = AnomalyDetector.load(detector.save(tmp_path / "model.joblib"))

    np.testing.assert_array_equal(loaded.score(train, baselines), detector.score(train, baselines))
    assert loaded.threshold == detector.threshold
    with pytest.raises(KeyError, match="h_kurtosis"):
        AnomalyDetector(features=("h_kurtosis",)).fit(train.drop(columns="h_kurtosis"), baselines)
