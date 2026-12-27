"""1D-CNN 命令行训练（合成数据、CPU）：结果格式与随机森林 / SVM 基线一致，保存的模型可重新加载。"""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from idam.bearing.cnn import CnnFailureLocationClassifier, load_signals
from idam.bearing.metadata import BEARINGS, FAILURE_LOCATIONS
from idam.bearing.train_cnn import main
from idam.training import class_weights

CONDITION_1 = ("Bearing1_1", "Bearing1_2", "Bearing1_3", "Bearing1_4", "Bearing1_5")

CONFIG = """
data_root = "{data_root}"
results_dir = "{results_dir}"
split = "within_bearing_time"

[classifier]
models = ["random_forest", "svm"]
accuracy_bin_width = 0.025

[cnn]
segment_length = 256
train_stride = 128
predict_stride = 256
val_fraction = 0.2
epochs = 2
batch_size = 64
lr = 1e-3
weight_decay = 1e-4
dropout = 0.5
class_weight = "balanced"
amp = true
seed = 0
"""


def noisy(bearing_id: str):
    """512 点的合成振动信号，幅值按失效部位区分。"""
    scale = 1 + FAILURE_LOCATIONS.index(BEARINGS[bearing_id].failure_location)

    def signal(i: int):
        x = np.random.default_rng(i).normal(size=(2, 512)) * scale
        return x[0], x[1]
    return signal


@pytest.fixture
def config(data_root, write_bearing, tmp_path):
    for bearing_id in CONDITION_1:
        write_bearing(bearing_id, signal=noisy(bearing_id))
    path = tmp_path / "bearing.toml"
    path.write_text(
        CONFIG.format(data_root=data_root.as_posix(), results_dir=(tmp_path / "results").as_posix()), encoding="utf-8"
    )
    return path


def test_training_run_writes_baseline_format_results_and_a_reloadable_model(config, data_root, tmp_path):
    main(["--config", str(config), "--device", "cpu"])

    split_dir = tmp_path / "results" / "cls" / "within_bearing_time"
    out = split_dir / "cnn1d"
    for name in ("best.pt", "train.log", "history.csv", "metrics.json", "predictions.csv",
                 "accuracy_over_progress.csv", "confusion_matrix.png", "accuracy_over_progress.png", "training_curves.png"):
        assert (out / name).exists(), name
    history = pd.read_csv(out / "history.csv")
    assert history["epoch"].tolist() == [1, 2]

    # 测试为 5 个轴承 55%~70% 的 93 个快照；训练窗口 215 个快照中 171 个训练、44 个验证
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert (metrics["model"], metrics["split"], metrics["n_samples"]) == ("cnn1d", "within_bearing_time", 93)
    assert (metrics["n_train"], metrics["n_val"]) == (171, 44)
    assert metrics["best_epoch"] in (1, 2)
    assert (metrics["device"], metrics["device_name"]) == ("cpu", None)  # 只有 CUDA 上才记录 GPU 型号
    assert len(metrics["confusion_matrix"]) == 4

    # 与基线相同的逐快照预测格式；保存的最优模型重新加载后给出相同的概率
    predictions = pd.read_csv(out / "predictions.csv")
    prob_cols = [f"prob_{c}" for c in FAILURE_LOCATIONS]
    assert list(predictions.columns) == [
        "bearing_id", "snapshot_index", "life_progress", "true_location", "pred_location", "confidence", *prob_cols, "correct"]
    loaded = CnnFailureLocationClassifier.load(out / "best.pt")
    assert loaded.info["epoch"] == metrics["best_epoch"]
    reloaded = loaded.predict(load_signals(data_root, predictions), predictions["bearing_id"])
    np.testing.assert_allclose(reloaded[prob_cols].to_numpy(), predictions[prob_cols].to_numpy(), atol=1e-6)

    # 汇总表与随机森林 / SVM 同一格式，cnn1d 占一行
    summary = pd.read_csv(split_dir / "summary.csv").set_index("model")
    assert summary.loc["cnn1d", "n_test"] == 93
    assert summary.loc["cnn1d", "accuracy"] == pytest.approx(metrics["accuracy"])
    assert {f"acc_{b}" for b in CONDITION_1} <= set(summary.columns)


def test_training_without_gpu_is_reported(tmp_path, monkeypatch):
    config = tmp_path / "bearing.toml"
    config.write_text(CONFIG.format(data_root=tmp_path.as_posix(), results_dir=tmp_path.as_posix()), encoding="utf-8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(SystemExit, match="CUDA"):
        main(["--config", str(config)])


def test_class_weight_is_either_balanced_or_none():
    y = np.array([0, 0, 0, 1])

    # balanced 同 scikit-learn：n / (类别数 × 该类片段数)
    np.testing.assert_allclose(class_weights("balanced", y, 2, "cnn"), [4 / 6, 4 / 2])
    assert class_weights("none", y, 2, "cnn") is None
    with pytest.raises(ValueError, match=r"\[cnn\] class_weight 应为 'balanced' 或 'none'"):
        class_weights("balance", y, 2, "cnn")


def test_misspelled_class_weight_is_reported_before_reading_data(tmp_path):
    # 数据目录为空：如果不先检查配置，报的会是缺少轴承数据
    config = tmp_path / "bearing.toml"
    config.write_text(
        CONFIG.format(data_root=tmp_path.as_posix(), results_dir=tmp_path.as_posix())
        .replace('class_weight = "balanced"', 'class_weight = "Balanced"'),
        encoding="utf-8",
    )

    with pytest.raises(SystemExit, match="class_weight 应为 'balanced' 或 'none'，实际为 'Balanced'"):
        main(["--config", str(config), "--device", "cpu"])
