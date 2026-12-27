"""模型对比表与对比图：只从各模型的指标文件生成，模型按固定顺序排列。"""

import json

import pandas as pd
import pytest

from idam.bearing.compare_models import main

SPLIT = "within_bearing_time"
CONFIG = """
results_dir = "{results_dir}"
split = "within_bearing_time"
"""
BINS = [(0.55, 0.60), (0.60, 0.65), (0.65, 0.70)]


def write_classifier(split_dir, model: str, accuracy: float) -> None:
    out = split_dir / model
    out.mkdir(parents=True)
    metrics = {
        "model": model, "accuracy": accuracy, "macro_f1": accuracy - 0.1, "train_accuracy": 1.0,
        "n_train": 171, "n_samples": 93,
        "per_bearing": [{"bearing_id": "Bearing1_4", "accuracy": accuracy}, {"bearing_id": "Bearing1_5", "accuracy": 0.5}],
    }
    if model in ("rnn", "lstm"):
        metrics |= {"n_val": 44, "best_epoch": 7, "train_seconds": 3.5}
    (out / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    pd.DataFrame({
        "progress_lo": [lo for lo, _ in BINS], "progress_hi": [hi for _, hi in BINS], "n": [30, 31, 32],
        "accuracy": [1.0, 1.0, accuracy], "Bearing1_4": [1.0, 1.0, accuracy], "Bearing1_5": [1.0, None, 0.5],
    }).to_csv(out / "accuracy_over_progress.csv", index=False)


def write_regressor(split_dir, model: str, rmse: float) -> None:
    out = split_dir / model
    out.mkdir(parents=True)
    entry = {"n": 93, "rmse": rmse, "mae": rmse / 2, "bias": 1.0, "phm_score": 10.0, "interval_coverage": 0.5,
             "per_bearing": {"Bearing1_1": {"n": 19, "rmse": 1.0}}}
    metrics = {"model": model, "evaluation": "leave_one_bearing_out",
               "intervals": {"55%~70%": entry, "55%~100%": entry | {"n": 280, "rmse": 2 * rmse}}}
    (out / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


@pytest.fixture
def results(tmp_path):
    root = tmp_path / "results"
    for model, acc in {"svm": 0.97, "lstm": 0.9, "random_forest": 0.95, "cnn1d": 1.0, "rnn": 0.8}.items():
        write_classifier(root / "cls" / SPLIT, model, acc)
    for model, rmse in {"lstm": 30.0, "gbr": 41.7, "random_forest": 39.1}.items():
        write_regressor(root / "rul" / SPLIT, model, rmse)
    config = tmp_path / "bearing.toml"
    config.write_text(CONFIG.format(results_dir=root.as_posix()), encoding="utf-8")
    return config, root / "comparison" / SPLIT


def test_classification_table_lists_all_models_in_report_order(results):
    config, out = results

    main(["--config", str(config)])

    table = pd.read_csv(out / "classification.csv")
    assert table["model"].tolist() == ["random_forest", "svm", "cnn1d", "rnn", "lstm"]
    assert table["name"].tolist() == ["随机森林", "SVM", "1D-CNN", "RNN", "LSTM"]
    assert table.set_index("model").loc["lstm", ["accuracy", "macro_f1", "n_test", "acc_Bearing1_4"]].tolist() == \
        pytest.approx([0.9, 0.8, 93, 0.9])
    # 只有深度模型有验证集和最优 epoch
    assert table["n_val"].isna().tolist() == [True, True, True, False, False]
    assert table.set_index("model").loc["rnn", "best_epoch"] == 7


def test_regression_table_has_one_row_per_model_and_interval(results):
    config, out = results

    main(["--config", str(config)])

    table = pd.read_csv(out / "regression.csv")
    assert list(zip(table["model"], table["interval"])) == [
        ("random_forest", "55%~70%"), ("random_forest", "55%~100%"), ("gbr", "55%~70%"), ("gbr", "55%~100%"),
        ("lstm", "55%~70%"), ("lstm", "55%~100%")]
    assert {"rmse", "mae", "bias", "phm_score", "interval_coverage", "n"} <= set(table.columns)
    assert "per_bearing" not in table.columns
    assert table["rmse"].tolist() == [39.1, 78.2, 41.7, 83.4, 30.0, 60.0]


def test_accuracy_curves_of_all_classifiers_are_combined_and_plotted(results):
    config, out = results

    main(["--config", str(config)])

    curves = pd.read_csv(out / "accuracy_over_progress.csv")
    assert len(curves) == 5 * len(BINS)
    assert list(dict.fromkeys(curves["model"])) == ["random_forest", "svm", "cnn1d", "rnn", "lstm"]
    assert curves.loc[curves["model"] == "rnn", "accuracy"].tolist() == [1.0, 1.0, 0.8]
    assert (out / "accuracy_over_progress.png").stat().st_size > 0


def test_missing_results_are_reported(tmp_path):
    config = tmp_path / "bearing.toml"
    config.write_text(CONFIG.format(results_dir=(tmp_path / "empty").as_posix()), encoding="utf-8")

    with pytest.raises(SystemExit, match="metrics.json"):
        main(["--config", str(config)])
