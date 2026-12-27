"""RNN / LSTM 命令行训练（合成数据、CPU）：结果格式与随机森林 / SVM 基线一致，保存的模型可对快照特征表重新预测。"""

import json

import numpy as np
import pandas as pd
import pytest

from idam.bearing.dataset import build_snapshot_table
from idam.bearing.metadata import BEARINGS, FAILURE_LOCATIONS
from idam.bearing.preprocessing import FeaturePreprocessor
from idam.bearing.sequence import SequenceFailureLocationClassifier
from idam.bearing.train_rnn import main

CONDITION_1 = ("Bearing1_1", "Bearing1_2", "Bearing1_3", "Bearing1_4", "Bearing1_5")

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
models = ["random_forest", "svm"]
accuracy_bin_width = 0.025

[rnn]
models = ["rnn", "lstm"]
seq_len = 10
val_fraction = 0.2
hidden_size = 8
num_layers = 1
dropout = 0.3
epochs = 2
batch_size = 32
lr = 1e-3
weight_decay = 1e-4
class_weight = "balanced"
seed = 0
"""


def degrading(bearing_id: str):
    """幅值按失效部位区分、并随寿命进度增大的合成振动信号。"""
    scale = 1 + FAILURE_LOCATIONS.index(BEARINGS[bearing_id].failure_location)
    lifetime = BEARINGS[bearing_id].lifetime_min

    def signal(i: int):
        x = np.random.default_rng(i).normal(size=(2, 256)) * scale * (1 + 2 * i / lifetime)
        return x[0], x[1]
    return signal


@pytest.fixture
def config(data_root, write_bearing, tmp_path):
    for bearing_id in CONDITION_1:
        write_bearing(bearing_id, signal=degrading(bearing_id))
    path = tmp_path / "bearing.toml"
    path.write_text(
        CONFIG.format(data_root=data_root.as_posix(), results_dir=(tmp_path / "results").as_posix()), encoding="utf-8"
    )
    return path


def test_training_run_writes_baseline_format_results_and_reloadable_models(config, data_root, tmp_path):
    main(["--config", str(config), "--device", "cpu"])

    results = tmp_path / "results"
    split_dir = results / "cls" / "within_bearing_time"
    shared = FeaturePreprocessor.load(results / "preprocessor_within_bearing_time.joblib")
    prob_cols = [f"prob_{c}" for c in FAILURE_LOCATIONS]
    for name in ("rnn", "lstm"):
        out = split_dir / name
        for filename in ("model.joblib", "train.log", "history.csv", "metrics.json", "predictions.csv",
                         "accuracy_over_progress.csv", "confusion_matrix.png", "accuracy_over_progress.png",
                         "training_curves.png", "history_check.csv"):
            assert (out / filename).exists(), f"{name}/{filename}"
        assert pd.read_csv(out / "history.csv")["epoch"].tolist() == [1, 2]

        # 终点与 1D-CNN 相同：测试 93 个，训练窗口 215 个中 171 个训练、44 个验证；工况 1 的序列都不需要补齐
        metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        assert (metrics["model"], metrics["split"], metrics["n_samples"]) == (name, "within_bearing_time", 93)
        assert (metrics["n_train"], metrics["n_val"], metrics["seq_len"]) == (171, 44, 10)
        assert metrics["n_padded"] == {"train": 0, "val": 0, "test": 0}
        assert (metrics["device"], metrics["device_name"]) == ("cpu", None)
        assert len(metrics["confusion_matrix"]) == 4

        # 只用最近 10、5、3、1 个快照时的测试结果；10 个时与 metrics.json 相同
        check = pd.read_csv(out / "history_check.csv")
        assert check["max_history"].tolist() == [10, 5, 3, 1]
        assert check["n"].tolist() == [93] * 4 and check["n_padded"].tolist() == [0, 93, 93, 93]
        assert check["accuracy"].iloc[0] == pytest.approx(metrics["accuracy"])

        predictions = pd.read_csv(out / "predictions.csv")
        assert list(predictions.columns) == [
            "bearing_id", "snapshot_index", "life_progress", "true_location", "pred_location", "confidence",
            *prob_cols, "correct"]
        assert predictions.groupby("bearing_id")["snapshot_index"].agg(["min", "max"]).loc["Bearing1_1"].tolist() == [68, 86]

        # 输入特征与随机森林 / SVM 共用同一个预处理器
        loaded = SequenceFailureLocationClassifier.load(out / "model.joblib")
        assert loaded.info["epoch"] == metrics["best_epoch"]
        assert loaded.preprocessor.selected_features == shared.selected_features
        # 诊断时传入 Bearing1_1 截至 70% 的全部快照，测试快照的预测与训练时相同
        table = build_snapshot_table(data_root, ["Bearing1_1"], (0.0, 0.70))
        reloaded = loaded.predict(table).loc[table["snapshot_index"] >= 68]
        expected = predictions[predictions["bearing_id"] == "Bearing1_1"]
        np.testing.assert_allclose(reloaded[prob_cols].to_numpy(), expected[prob_cols].to_numpy(), atol=1e-6)

    summary = pd.read_csv(split_dir / "summary.csv").set_index("model")
    assert summary.loc[["rnn", "lstm"], "n_test"].tolist() == [93, 93]
    assert {f"acc_{b}" for b in CONDITION_1} <= set(summary.columns)


def test_misspelled_class_weight_is_reported_before_reading_data(tmp_path):
    config = tmp_path / "bearing.toml"
    config.write_text(
        CONFIG.format(data_root=tmp_path.as_posix(), results_dir=tmp_path.as_posix())
        .replace('class_weight = "balanced"', 'class_weight = "balance"'),
        encoding="utf-8",
    )

    with pytest.raises(SystemExit, match=r"\[rnn\] class_weight 应为 'balanced' 或 'none'，实际为 'balance'"):
        main(["--config", str(config), "--device", "cpu"])
