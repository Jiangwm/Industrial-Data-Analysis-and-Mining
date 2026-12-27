"""S2 诊断服务命令行（合成数据）：fit 按轴承留一拟合异常检测模型，replay 按时间顺序回放并写出逐快照结果与汇总。"""

from contextlib import redirect_stdout
import io
import json
import math
import re

import numpy as np
import pandas as pd
import pytest

from idam.bearing.diagnosis import AnomalyDetector, DiagnosisService, detector_path
from idam.bearing.diagnosis.cli import main, summarize_replay
from idam.bearing.metadata import BEARINGS, FAILURE_LOCATIONS
from idam.bearing.train_classifier import main as train_classifier
from idam.bearing.train_rul import main as train_rul
from idam.config import load_config

CONDITION_1 = ("Bearing1_1", "Bearing1_2", "Bearing1_3", "Bearing1_4", "Bearing1_5")
REPLAYED = "Bearing1_5"

CONFIG = """
data_root = "{data_root}"
results_dir = "{results_dir}"
split = "within_bearing_time"

[preprocessor]
baseline_normalize = true
corr_threshold = 0.95
pca = true
pca_variance = 0.95

[classifier]
models = ["svm"]
accuracy_bin_width = 0.025

[classifier.svm]
random_state = 0

[rul]
models = ["random_forest"]
train_progress = [0.20, 1.0]
eval_intervals = [[0.55, 0.70], [0.55, 1.0]]
quantiles = [0.1, 0.9]

[rul.random_forest]
n_estimators = 20
random_state = 0

[diagnosis]
classifier = "svm"
rul_model = "random_forest"
n_consecutive = 3

[diagnosis.anomaly]
threshold_quantile = 0.99
n_estimators = 50
random_state = 0
"""


def degrading(bearing_id: str):
    """幅值按失效部位区分，并在 40% 寿命进度之后随退化迅速增大的合成振动信号。"""
    scale = 1 + FAILURE_LOCATIONS.index(BEARINGS[bearing_id].failure_location)
    lifetime = BEARINGS[bearing_id].lifetime_min

    def signal(i: int):
        p = i / lifetime
        x = np.random.default_rng(i).normal(size=(2, 256)) * scale * (1 + 20 * max(p - 0.4, 0) ** 2)
        x[:, ::32] *= 1 + 10 * max(p - 0.4, 0)  # 周期冲击随退化增强
        return x[0], x[1]
    return signal


@pytest.fixture(scope="module")
def run(module_data_root, module_write_bearing, tmp_path_factory):
    """训练分类器与剩余寿命模型后运行 fit 与 replay，返回 (配置路径, 诊断服务的结果目录, replay 的打印输出)。"""
    for bearing_id in CONDITION_1:
        module_write_bearing(bearing_id, signal=degrading(bearing_id))
    tmp = tmp_path_factory.mktemp("diagnosis")
    config = tmp / "bearing.toml"
    config.write_text(
        CONFIG.format(data_root=module_data_root.as_posix(), results_dir=(tmp / "results").as_posix()), encoding="utf-8"
    )
    with redirect_stdout(io.StringIO()):
        train_classifier(["--config", str(config)])
        train_rul(["--config", str(config)])
        main(["fit", "--config", str(config)])
    printed = io.StringIO()
    with redirect_stdout(printed):
        main(["replay", REPLAYED, "--every", "10", "--config", str(config)])
    return config, tmp / "results" / "diagnosis" / "within_bearing_time", printed.getvalue()


def test_fit_trains_one_detector_per_bearing_without_that_bearing(run):
    _, out_dir, _ = run
    model_dir = out_dir / "anomaly_detector"

    assert sorted(p.name for p in model_dir.glob("*.joblib")) == [f"model_{b}.joblib" for b in CONDITION_1]
    summary = json.loads((out_dir / "anomaly_detector.json").read_text(encoding="utf-8"))
    assert summary["evaluation"] == "leave_one_bearing_out" and summary["health_progress"] == [0.0, 0.1]
    for held_out in CONDITION_1:
        detector = AnomalyDetector.load(detector_path(model_dir, held_out))
        others = [b for b in CONDITION_1 if b != held_out]
        assert detector.train_bearings == tuple(others)
        # 训练快照为其余 4 个轴承前 10% 寿命进度内的全部快照
        assert detector.n_train == sum(math.floor(0.1 * BEARINGS[b].lifetime_min) for b in others)
        fold = next(f for f in summary["folds"] if f["held_out"] == held_out)
        assert fold["threshold"] == pytest.approx(detector.threshold)
        assert fold["train_score_range"][0] <= detector.threshold <= fold["train_score_range"][1]


def test_replay_writes_one_row_per_snapshot_matching_the_service(run):
    config, out_dir, _ = run
    replay = pd.read_csv(out_dir / f"replay_{REPLAYED}.csv")

    assert replay["snapshot_index"].tolist() == list(range(1, 53))
    assert (replay["true_rul_min"] == 52 - replay["snapshot_index"]).all()
    assert (replay["true_failure_location"] == "compound").all()
    triggered = replay[replay["triggered"]]
    assert len(triggered) > 0, "合成数据的退化应触发预测"
    trigger = int(triggered["snapshot_index"].iloc[0])
    before = replay[replay["snapshot_index"] < trigger]
    assert before["failure_location"].isna().all() and before["rul_pred_min"].isna().all()
    assert triggered["failure_location"].notna().all() and triggered["rul_pred_min"].notna().all()
    assert (triggered["snapshot_index"].diff().dropna() == 1).all()  # 合成数据退化后一直异常，触发后没有复位
    for column in ("peak_ratio_BPFO", "change_h_rms", "anomaly_score", "risk_level", "matched_fault_frequencies"):
        assert column in replay

    service = DiagnosisService.from_config(load_config(config))
    for k in (trigger, 52):
        report = service.diagnose(REPLAYED, k)
        row = replay.set_index("snapshot_index").loc[k]
        assert report.anomaly_start_index == row["anomaly_start_index"]
        assert report.rul_pred_min == pytest.approx(row["rul_pred_min"])
        assert report.failure_location == row["failure_location"]


def test_replay_summary_and_figure(run):
    _, out_dir, _ = run
    replay = pd.read_csv(out_dir / f"replay_{REPLAYED}.csv")
    summary = pd.read_csv(out_dir / "summary.csv")

    assert summary["bearing_id"].tolist() == [REPLAYED]
    row = summary.iloc[0]
    trigger = replay[replay["triggered"]].iloc[0]
    assert row["trigger_index"] == trigger["snapshot_index"]
    assert (row["n_triggers"], row["n_resets"], row["last_trigger_index"]) == (1, 0, trigger["snapshot_index"])
    assert row["true_rul_at_trigger"] == 52 - trigger["snapshot_index"]
    assert row["rul_pred_at_trigger"] == pytest.approx(trigger["rul_pred_min"])
    assert row["pred_location_at_trigger"] == trigger["failure_location"]
    assert bool(row["location_correct_at_trigger"]) == (trigger["failure_location"] == "compound")
    assert (out_dir / "anomaly_scores.png").stat().st_size > 0


def test_replay_prints_every_nth_snapshot_and_each_change(run):
    _, out_dir, printed = run
    replay = pd.read_csv(out_dir / f"replay_{REPLAYED}.csv")

    shown = [int(m) for m in re.findall(rf"^{REPLAYED} 第\s+(\d+) 个快照", printed, flags=re.M)]

    changed = (replay["triggered"] != replay["triggered"].shift()) | (replay["risk_level"] != replay["risk_level"].shift())
    events = set(replay.loc[changed, "snapshot_index"].iloc[1:])  # 第 1 个快照没有“上一步”
    assert shown == sorted({1, 10, 20, 30, 40, 50, 52} | events)


def test_summarize_replay_compares_trigger_with_truth_and_reference_onsets():
    rows = []
    for k in range(1, 53):
        triggered = k >= 37
        rows.append({
            "bearing_id": "Bearing1_5", "snapshot_index": k, "life_progress": k / 52,
            "anomaly_score": 0.9 if k >= 35 else 0.1, "anomaly_threshold": 0.5,
            "is_anomalous": k >= 35 or k == 20, "triggered": triggered, "anomaly_start_index": 35 if triggered else None,
            "failure_location": ("outer_race" if k < 45 else "compound") if triggered else None,
            "failure_location_confidence": 0.9 if triggered else None,
            "rul_pred_min": 10.0 if triggered else None, "rul_lower_min": 5.0 if triggered else None,
            "rul_upper_min": 20.0 if triggered else None,
            "risk_level": "low" if not triggered else ("medium" if k < 45 else "high"),
            "matched_fault_frequencies": "BPFO" if triggered else "",
            # 前 5 个快照为 1 ± 0.01；第 30 个起 1.5 倍（超过 3σ），第 40 个起 2 倍
            "change_h_rms": 1 + 0.01 * (-1) ** k if k <= 29 else (1.5 if k < 40 else 2.0),
            "true_failure_location": "compound", "true_rul_min": 52 - k,
        })

    s = summarize_replay(pd.DataFrame(rows))

    assert (s["anomaly_start_index"], s["trigger_index"]) == (35, 37)
    assert (s["n_triggers"], s["n_resets"], s["last_trigger_index"]) == (1, 0, 37)
    assert s["trigger_progress"] == pytest.approx(37 / 52)
    assert s["n_anomalous_before_start"] == 1
    assert (s["rms_3sigma_onset_index"], s["rms_double_onset_index"]) == (30, 40)
    assert s["pred_location_at_trigger"] == "outer_race" and not s["location_correct_at_trigger"]
    assert s["location_accuracy_after_trigger"] == pytest.approx(8 / 16)  # 第 45~52 个判对
    assert (s["rul_pred_at_trigger"], s["true_rul_at_trigger"], s["rul_error_at_trigger"]) == (10.0, 15, -5.0)
    assert s["rul_in_interval_at_trigger"]
    assert (s["first_medium_index"], s["first_high_index"], s["true_rul_at_first_high"]) == (37, 45, 7)
    assert s["risk_level_changes"] == 2 and s["n_high"] == 8
    assert s["matched_at_trigger"] == "BPFO"


def test_summarize_replay_counts_resets_and_keeps_the_first_trigger():
    # 第 10~14 个触发（起始第 8 个），第 15 个复位；第 30 个起再次触发（起始第 28 个）
    rows = []
    for k in range(1, 53):
        start = 8 if 10 <= k <= 14 else (28 if k >= 30 else None)
        triggered = start is not None
        rows.append({
            "bearing_id": "Bearing1_5", "snapshot_index": k, "life_progress": k / 52, "anomaly_threshold": 0.5,
            "is_anomalous": 8 <= k <= 12 or k >= 28, "triggered": triggered, "anomaly_start_index": start,
            "failure_location": "outer_race" if k < 30 and triggered else ("compound" if triggered else None),
            "failure_location_confidence": 0.8 if triggered else None,
            "rul_pred_min": 20.0 if triggered else None, "rul_lower_min": 10.0 if triggered else None,
            "rul_upper_min": 40.0 if triggered else None,
            "risk_level": "medium" if triggered else "low", "matched_fault_frequencies": "",
            "true_failure_location": "compound", "true_rul_min": 52 - k,
        })

    s = summarize_replay(pd.DataFrame(rows))

    assert (s["anomaly_start_index"], s["trigger_index"], s["pred_location_at_trigger"]) == (8, 10, "outer_race")
    assert (s["n_triggers"], s["n_resets"], s["last_trigger_index"]) == (2, 1, 30)
    assert s["n_anomalous_before_start"] == 0
    # 触发期间的快照：第 10~14 个（外圈）与第 30~52 个（复合故障）
    assert s["location_accuracy_after_trigger"] == pytest.approx(23 / 28)
    assert s["risk_level_changes"] == 3
