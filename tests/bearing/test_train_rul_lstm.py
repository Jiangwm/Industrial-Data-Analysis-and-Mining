"""LSTM 剩余寿命命令行训练（合成数据、CPU）：按轴承留一时每折及其内层验证都不见留出的轴承，结果格式与随机森林 / GBR 相同。"""

import json

import numpy as np
import pandas as pd
import pytest

from idam.bearing.dataset import build_snapshot_table
from idam.bearing.metadata import BEARINGS
from idam.bearing.sequence import SequenceRulPredictor
from idam.bearing.train_rul import predictor_path
from idam.bearing.train_rul_lstm import main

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
train_progress = [0.20, 1.0]
eval_intervals = [[0.55, 0.70], [0.55, 1.0]]
quantiles = [0.1, 0.9]

[rul.lstm]
seq_len = 10
hidden_size = 8
num_layers = 1
dropout = 0.2
epochs = 2
batch_size = 64
lr = 1e-3
weight_decay = 1e-4
n_members = 2
seed = 0
"""


def degrading(lifetime: int):
    """幅值随寿命进度增大、峭度在末期升高的合成振动信号。"""
    def signal(i: int):
        rng = np.random.default_rng(i)
        p = i / lifetime
        x = rng.normal(size=(2, N)) * (1 + 4 * p)
        x[:, ::32] *= 1 + 10 * p**3
        return x[0], x[1]
    return signal


@pytest.fixture
def config(data_root, write_bearing, tmp_path):
    for bearing_id in CONDITION_1:
        write_bearing(bearing_id, signal=degrading(BEARINGS[bearing_id].lifetime_min))
    path = tmp_path / "bearing.toml"
    path.write_text(
        CONFIG.format(data_root=data_root.as_posix(), results_dir=(tmp_path / "results").as_posix()), encoding="utf-8"
    )
    return path


def test_leave_one_bearing_out_never_trains_or_validates_on_the_bearing_it_predicts(config, data_root, tmp_path):
    main(["--config", str(config), "--device", "cpu"])

    split_dir = tmp_path / "results" / "rul" / "within_bearing_time"
    model_dir = split_dir / "lstm"
    for filename in ("metrics.json", "predictions.csv", "rul_curves.png", "history.csv", "train.log",
                     "validation_curves.png", "history_check.csv"):
        assert (model_dir / filename).exists(), filename
    metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    assert (metrics["model"], metrics["evaluation"], metrics["n_members"]) == ("lstm", "leave_one_bearing_out", 2)
    assert metrics["interval_method"] == "seed_ensemble_quantiles"
    # 每个轴承的第一个训练终点前都有 9 个快照（Bearing1_5 为第 11 个），没有需要补齐的序列
    assert metrics["n_padded"] == {"train": 0, "test": 0}
    # 与随机森林 / GBR 相同的测试快照：55%~100% 内 280 个，55%~70% 内 93 个
    assert metrics["intervals"]["55%~100%"]["n"] == 280 and metrics["intervals"]["55%~70%"]["n"] == 93
    assert not (model_dir / "model.joblib").exists()
    for fold in metrics["folds"]:
        (held_out,) = fold["test_bearings"]
        assert held_out not in fold["train_bearings"]
        # 内层验证依次留出其余 4 个训练轴承，测试轴承不参与选 epoch
        assert sorted(fold["validation_bearings"]) == sorted(fold["train_bearings"])
        assert 1 <= fold["epochs"] <= 2
        expected = sum(BEARINGS[b].lifetime_min - int(0.2 * BEARINGS[b].lifetime_min) for b in fold["train_bearings"])
        assert fold["n_train"] == expected
        path = predictor_path(model_dir, held_out)
        assert path.name == f"model_{held_out}.joblib"
        predictor = SequenceRulPredictor.load(path)
        assert len(predictor.networks) == 2 and predictor.info["held_out"] == held_out
        # 预处理器只在这一折的训练快照上拟合
        assert predictor.preprocessor.scaler.n_samples_seen_ == expected
    history = pd.read_csv(model_dir / "history.csv")
    inner = history[history["stage"] == "inner"]
    assert (inner["validation_bearing"] != inner["fold"]).all()

    predictions = pd.read_csv(model_dir / "predictions.csv")
    assert set(predictions["bearing_id"]) == set(CONDITION_1)
    assert "n_history" not in predictions.columns  # 与随机森林 / GBR 的格式相同
    assert (predictions["rul_lower_min"] <= predictions["rul_pred_min"]).all()
    assert (predictions["rul_pred_min"] <= predictions["rul_upper_min"]).all()

    # 诊断时传入 Bearing1_3 的快照特征表，加载留出它的那一折，预测与训练时相同
    table = build_snapshot_table(data_root, ["Bearing1_3"], (0.0, 1.0))
    reloaded = SequenceRulPredictor.load(predictor_path(model_dir, "Bearing1_3")).predict(table)
    expected = predictions[predictions["bearing_id"] == "Bearing1_3"]
    reloaded = reloaded.loc[table["snapshot_index"].isin(expected["snapshot_index"])]
    np.testing.assert_allclose(reloaded["rul_pred_min"].to_numpy(), expected["rul_pred_min"].to_numpy(), rtol=1e-5)

    # 汇总表与 history_check.csv：每个区间一行；只用最近 10 个快照时与 summary.csv 相同
    summary = pd.read_csv(split_dir / "summary.csv")
    assert summary["model"].tolist() == ["lstm", "lstm"] and summary["interval"].tolist() == ["55%~70%", "55%~100%"]
    assert set(summary["evaluation"]) == {"leave_one_bearing_out"}
    check = pd.read_csv(model_dir / "history_check.csv")
    assert check["max_history"].tolist() == [10, 10, 5, 5, 3, 3, 1, 1]
    assert check["n"].tolist() == [93, 280] * 4
    np.testing.assert_allclose(check["rmse"].iloc[:2], summary["rmse"])
