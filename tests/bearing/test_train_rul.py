"""剩余寿命训练方式：何时按轴承留一、各折不见留出轴承、诊断某轴承时加载哪个模型。"""

from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from idam.bearing.metadata import BEARINGS
from idam.bearing.rul import RulPredictor
from idam.bearing.splits import get_split_scheme
from idam.bearing.train_rul import main, plan_folds, predictor_path

CONDITION_1 = ("Bearing1_1", "Bearing1_2", "Bearing1_3", "Bearing1_4", "Bearing1_5")
N = 256

CONFIG = """
data_root = "{data_root}"
results_dir = "{results_dir}"
split = "within_bearing_time"

[preprocessor]
baseline_normalize = true
corr_threshold = 0.95
pca = true
pca_variance = 0.95

[rul]
models = ["random_forest"]
train_progress = [0.20, 1.0]
eval_intervals = [[0.55, 0.70], [0.55, 1.0]]
quantiles = [0.1, 0.9]

[rul.random_forest]
n_estimators = 20
random_state = 0
"""


def degrading(lifetime: int):
    """幅值随寿命进度增大、峭度在末期升高的合成振动信号。"""
    def signal(i: int):
        rng = np.random.default_rng(i)
        p = i / lifetime
        x = rng.normal(size=(2, N)) * (1 + 4 * p)
        x[:, ::32] *= 1 + 10 * p**3  # 周期冲击随退化增强
        return x[0], x[1]
    return signal


@pytest.fixture
def condition_1_run(data_root, write_bearing, tmp_path):
    for bearing_id in CONDITION_1:
        write_bearing(bearing_id, signal=degrading(BEARINGS[bearing_id].lifetime_min))
    results_dir = tmp_path / "results"
    config = tmp_path / "bearing.toml"
    config.write_text(
        CONFIG.format(data_root=data_root.as_posix(), results_dir=results_dir.as_posix()), encoding="utf-8"
    )

    def run(*extra: str):
        main(["--config", str(config), *extra])
        return results_dir / "rul" / "within_bearing_time" / "random_forest"

    return run


# ---------- 何时按轴承留一 ----------


def test_same_bearings_with_overlapping_windows_leave_one_bearing_out():
    folds = plan_folds(get_split_scheme("within_bearing_time"), (0.20, 1.0), (0.55, 1.0))

    assert [f.held_out for f in folds] == list(CONDITION_1)
    for fold in folds:
        assert fold.test_bearings == (fold.held_out,)
        assert set(fold.train_bearings) == set(CONDITION_1) - {fold.held_out}


def test_same_bearings_with_separate_windows_train_one_model():
    # 训练 20%~55%、测试 55%~100%：区间左开右闭，不重叠
    folds = plan_folds(get_split_scheme("within_bearing_time"), (0.20, 0.55), (0.55, 1.0))

    assert len(folds) == 1 and folds[0].held_out is None
    assert folds[0].train_bearings == folds[0].test_bearings == CONDITION_1


def test_fixed_bearing_split_trains_one_model_on_full_life():
    for name in ("fixed_bearing", "fixed_bearing_c12"):
        scheme = get_split_scheme(name)

        folds = plan_folds(scheme, (0.20, 1.0), (0.55, 1.0))

        assert len(folds) == 1 and folds[0].held_out is None
        assert (folds[0].train_bearings, folds[0].test_bearings) == (scheme.train_bearings, scheme.test_bearings)


def test_leave_one_out_needs_another_training_bearing():
    scheme = replace(get_split_scheme("within_bearing_time"), train_bearings=("Bearing1_1",), test_bearings=("Bearing1_1",))

    with pytest.raises(ValueError, match="Bearing1_1"):
        plan_folds(scheme, (0.20, 1.0), (0.55, 1.0))


# ---------- 命令行训练（合成数据） ----------


def test_leave_one_bearing_out_run_never_trains_on_the_bearing_it_predicts(condition_1_run):
    model_dir = condition_1_run()

    metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(model_dir / "predictions.csv")
    assert metrics["evaluation"] == "leave_one_bearing_out"
    # 55%~100% 内：56 + 73 + 72 + 55 + 24 个快照，55%~70% 内 93 个
    assert metrics["intervals"]["55%~100%"]["n"] == 280 and metrics["intervals"]["55%~70%"]["n"] == 93
    assert not (model_dir / "model.joblib").exists()
    for fold in metrics["folds"]:
        (held_out,) = fold["test_bearings"]
        assert held_out not in fold["train_bearings"]
        # 训练快照为其余 4 个轴承在 20%~100% 内的全部快照
        expected = sum(BEARINGS[b].lifetime_min - int(0.2 * BEARINGS[b].lifetime_min) for b in fold["train_bearings"])
        assert fold["n_train"] == expected
        predictor = RulPredictor.load(predictor_path(model_dir, held_out))
        assert predictor_path(model_dir, held_out).name == f"model_{held_out}.joblib"
        # 预处理器也只在这一折的训练快照上拟合
        assert predictor.preprocessor.scaler.n_samples_seen_ == expected
    assert set(predictions["bearing_id"]) == set(CONDITION_1)
    assert (predictions["rul_lower_min"] <= predictions["rul_pred_min"]).all()


def test_switching_training_mode_removes_the_other_modes_models(condition_1_run):
    model_dir = condition_1_run("--train-progress", "0.2", "0.55")
    assert (model_dir / "model.joblib").exists()
    assert predictor_path(model_dir, "Bearing1_3").name == "model.joblib"

    condition_1_run()

    assert not (model_dir / "model.joblib").exists()
    assert sorted(p.name for p in model_dir.glob("model*.joblib")) == [f"model_{b}.joblib" for b in CONDITION_1]
    summary = pd.read_csv(model_dir.parent / "summary.csv")
    assert set(summary["evaluation"]) == {"leave_one_bearing_out"}
    assert set(summary["train_progress"]) == {"20%~100%"}


def test_predictor_path_reports_a_bearing_without_model(tmp_path):
    (tmp_path / "model_Bearing1_2.joblib").touch()

    assert predictor_path(tmp_path, "Bearing1_2") == tmp_path / "model_Bearing1_2.joblib"
    with pytest.raises(FileNotFoundError, match="Bearing3_4"):
        predictor_path(tmp_path, "Bearing3_4")
