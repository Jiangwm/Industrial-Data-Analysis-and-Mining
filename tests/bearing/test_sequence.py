"""RNN / LSTM 的特征序列：序列只在一个轴承内、由序号连续的快照构成，终点落在各自的划分窗口内，
不足 10 个快照时用最早的快照补齐并在输出中给出真实快照数；网络输出形状；分类器与剩余寿命预测器的输出格式、
排序、保存与加载。"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from idam.bearing.metadata import FAILURE_LOCATIONS
from idam.bearing.preprocessing import FeaturePreprocessor
from idam.bearing.rul import rul_minutes
from idam.bearing.sequence import (
    HISTORY, SequenceFailureLocationClassifier, SequenceNet, SequenceRulPredictor, history_lengths,
    sequence_split_table, sequence_windows,
)
from idam.bearing.splits import build_split_table, get_split_scheme

CONDITION_1 = ("Bearing1_1", "Bearing1_2", "Bearing1_3", "Bearing1_4", "Bearing1_5")


def snapshots(bearing_id: str, indices) -> pd.DataFrame:
    return pd.DataFrame({"bearing_id": bearing_id, "snapshot_index": list(indices)})


def window_keys(table: pd.DataFrame, windows: np.ndarray) -> list[list[tuple[str, int]]]:
    keys = list(zip(table["bearing_id"], table["snapshot_index"]))
    return [[keys[p] for p in row] for row in windows]


# ---------- 序列的构造 ----------


def test_window_is_the_ten_consecutive_snapshots_of_the_same_bearing_ending_at_each_row():
    # 两个轴承的快照交错排列，且顺序打乱
    table = pd.concat([snapshots("Bearing1_1", range(1, 21)), snapshots("Bearing1_2", range(1, 21))])
    table = table.sample(frac=1, random_state=0).reset_index(drop=True)

    windows = sequence_windows(table, seq_len=10)

    assert windows.shape == (40, 10)
    for (bearing_id, t), row in zip(zip(table["bearing_id"], table["snapshot_index"]), window_keys(table, windows)):
        if t >= 10:
            assert row == [(bearing_id, i) for i in range(t - 9, t + 1)]
        assert {b for b, _ in row} == {bearing_id}  # 不跨轴承


def test_fewer_than_ten_snapshots_are_padded_by_repeating_the_earliest():
    table = snapshots("Bearing1_5", range(1, 5))

    (row,) = window_keys(table, sequence_windows(table, seq_len=10, ends=[3]))

    # 第 4 个快照之前只有 3 个快照：前面补 6 个第 1 个快照
    assert row == [("Bearing1_5", 1)] * 7 + [("Bearing1_5", i) for i in (2, 3, 4)]


def test_history_lengths_count_the_real_snapshots_of_each_sequence():
    table = snapshots("Bearing1_1", range(1, 21))

    lengths = history_lengths(sequence_windows(table, seq_len=10))

    assert lengths.tolist() == [*range(1, 11), *[10] * 10]


def test_max_history_keeps_only_the_latest_snapshots_and_pads_the_rest():
    table = snapshots("Bearing1_1", range(1, 21))

    windows = sequence_windows(table, seq_len=10, ends=[19], max_history=3)

    # 第 20 个快照只用第 18~20 个，前面补 7 个第 18 个，等价于调用方只传入最近 3 个快照
    (row,) = window_keys(table, windows)
    assert row == [("Bearing1_1", 18)] * 8 + [("Bearing1_1", 19), ("Bearing1_1", 20)]
    assert history_lengths(windows).tolist() == [3]
    for bad in (0, 11):
        with pytest.raises(ValueError, match="max_history"):
            sequence_windows(table, seq_len=10, max_history=bad)


def test_history_stops_at_a_gap_in_snapshot_indices():
    # 缺第 6、7 个快照：第 12 个快照的序列只用序号连续的第 8~12 个，再用第 8 个补齐
    table = snapshots("Bearing1_1", [*range(1, 6), *range(8, 21)])
    end = table.index[table["snapshot_index"] == 12]

    (row,) = window_keys(table, sequence_windows(table, seq_len=10, ends=end))

    assert row == [("Bearing1_1", 8)] * 5 + [("Bearing1_1", i) for i in range(8, 13)]


def test_duplicate_snapshots_are_rejected():
    table = pd.concat([snapshots("Bearing1_1", range(1, 5)), snapshots("Bearing1_1", [3])], ignore_index=True)

    with pytest.raises(ValueError, match="Bearing1_1.*3"):
        sequence_windows(table)


# ---------- 按划分方案构造序列终点（合成数据） ----------


@pytest.fixture(scope="module")
def condition_1(module_data_root, module_write_bearing):
    # 默认信号：第 i 个快照的水平通道恒为 i，因此 h_mean 等于快照序号，可以核对特征与快照的对应。
    # 这些测试只读取数据，整个模块共用一份
    for bearing_id in CONDITION_1:
        module_write_bearing(bearing_id)
    return module_data_root


def _keys(table: pd.DataFrame) -> list[tuple[str, int]]:
    return list(zip(table["bearing_id"], table["snapshot_index"]))


def _assert_windows_are_consecutive_within_one_bearing(table: pd.DataFrame, ends: pd.DataFrame) -> None:
    for (bearing_id, t), row in zip(_keys(ends), window_keys(table, sequence_windows(table, 10, ends.index))):
        assert row == [(bearing_id, i) for i in range(t - 9, t + 1)]


def test_sequence_ends_are_the_baseline_snapshots_and_inputs_may_precede_the_window(condition_1):
    scheme = get_split_scheme("within_bearing_time")

    table = sequence_split_table(condition_1, scheme, seq_len=10, val_fraction=0.2)

    # 训练 + 验证终点恰好是随机森林 / SVM 的训练快照，测试终点恰好是它们的测试快照
    baseline = build_split_table(condition_1, scheme, with_features=False)
    assert set(_keys(table[table["subset"].isin(["train", "val"])])) == set(_keys(baseline[baseline["subset"] == "train"]))
    assert set(_keys(table[table["subset"] == "test"])) == set(_keys(baseline[baseline["subset"] == "test"]))
    assert table["subset"].value_counts().to_dict() == {"train": 171, "test": 93, HISTORY: 45, "val": 44}
    # Bearing1_1：训练终点第 25~58 个，验证第 59~67 个，测试第 68~86 个；第 16~24 个只作输入
    b11 = table[table["bearing_id"] == "Bearing1_1"].set_index("snapshot_index")["subset"]
    assert b11.index.tolist() == list(range(16, 87))
    assert set(b11.loc[16:24]) == {HISTORY} and set(b11.loc[25:58]) == {"train"}
    assert set(b11.loc[59:67]) == {"val"} and set(b11.loc[68:86]) == {"test"}
    # 每个快照只出现一次，特征与快照对应
    assert not table.duplicated(["bearing_id", "snapshot_index"]).any()
    np.testing.assert_allclose(table["h_mean"], table["snapshot_index"])
    # 测试序列的前几个输入可以早于 55%（在线时已采集），但终点和标签只在 55%~70% 内
    _assert_windows_are_consecutive_within_one_bearing(table, table[table["subset"] != HISTORY])


def test_subsampled_training_ends_still_get_consecutive_snapshots(condition_1):
    scheme = replace(get_split_scheme("within_bearing_time"), train_max_snapshots=10)

    table = sequence_split_table(condition_1, scheme, seq_len=10, val_fraction=0.2)

    # 终点为等间隔抽取的 10 个训练快照（与随机森林 / SVM 相同），输入取抽样前的连续快照
    baseline = build_split_table(condition_1, scheme, with_features=False)
    ends = table[table["subset"].isin(["train", "val"])]
    assert set(_keys(ends)) == set(_keys(baseline[baseline["subset"] == "train"]))
    assert ends.groupby("bearing_id").size().tolist() == [10] * 5
    b11 = table[table["bearing_id"] == "Bearing1_1"]
    assert b11["snapshot_index"].tolist() == list(range(16, 87))
    assert (b11["subset"] == HISTORY).sum() == 71 - 10 - 19
    _assert_windows_are_consecutive_within_one_bearing(table, table[table["subset"] != HISTORY])


def test_fixed_bearing_style_split_needs_only_the_scheme(condition_1):
    # 与固定轴承划分结构相同：训练、测试轴承不相交
    scheme = replace(get_split_scheme("fixed_bearing"), train_bearings=CONDITION_1[:3], test_bearings=CONDITION_1[3:])

    table = sequence_split_table(condition_1, scheme, seq_len=10, val_fraction=0.2)

    assert set(table.loc[table["subset"].isin(["train", "val"]), "bearing_id"]) == set(CONDITION_1[:3])
    assert set(table.loc[table["subset"] == "test", "bearing_id"]) == set(CONDITION_1[3:])
    # Bearing1_4（122 个快照）：测试终点第 68~85 个，前面第 59~67 个只作输入，不是训练终点
    b14 = table[table["bearing_id"] == "Bearing1_4"].set_index("snapshot_index")["subset"]
    assert b14.index.tolist() == list(range(59, 86))
    assert set(b14.loc[59:67]) == {HISTORY} and set(b14.loc[68:85]) == {"test"}
    _assert_windows_are_consecutive_within_one_bearing(table, table[table["subset"] != HISTORY])


# ---------- 网络 ----------


@pytest.mark.parametrize("cell", ["rnn", "lstm"])
def test_network_maps_a_batch_of_sequences_to_one_output_per_class(cell):
    model = SequenceNet(cell, n_inputs=6, n_outputs=3, hidden_size=16).eval()

    with torch.no_grad():
        out = model(torch.randn(4, 10, 6))

    assert out.shape == (4, 3)
    assert torch.isfinite(out).all()


def test_unknown_cell_is_rejected():
    with pytest.raises(KeyError, match="gru"):
        SequenceNet("gru", n_inputs=6, n_outputs=3)


# ---------- 预测器：快照特征表 → 失效部位 / 剩余寿命 ----------

TRAINED = ("outer_race", "cage", "compound")  # 工况 1 没有内圈失效的轴承
LIVES = {"Bearing1_1": 123, "Bearing1_4": 122}


def feature_table(seed: int = 0) -> pd.DataFrame:
    """两个轴承各 30 个连续快照，带剩余寿命标签与 3 个随寿命进度变化的特征。"""
    rng = np.random.default_rng(seed)
    rows = []
    for bearing_id, life in LIVES.items():
        for i in range(31, 61):
            p = i / life
            rows.append({
                "bearing_id": bearing_id, "snapshot_index": i, "life_progress": p,
                "rul_min": life - i, "rul_norm": (life - i) / life,
                "h_rms": 1 + 3 * p + rng.normal(scale=0.1), "v_kurtosis": 3 + rng.normal(scale=0.3),
                "v_spec_entropy": 0.8 - 0.2 * p + rng.normal(scale=0.02),
            })
    return pd.DataFrame(rows)


@pytest.fixture
def preprocessor():
    return FeaturePreprocessor(corr_threshold=0.95, pca_variance=None).fit(feature_table())


@pytest.fixture
def classifier(preprocessor):
    torch.manual_seed(0)
    return SequenceFailureLocationClassifier("lstm", preprocessor, TRAINED, seq_len=10, hidden_size=8)


@pytest.fixture
def rul_predictor(preprocessor):
    torch.manual_seed(0)
    predictor = SequenceRulPredictor("lstm", preprocessor, seq_len=10, hidden_size=8, quantiles=(0.1, 0.9))
    for _ in range(3):
        predictor.add_network()
    return predictor


def test_classifier_gives_failure_location_confidence_and_all_four_probabilities(classifier):
    table = feature_table(seed=1)

    pred = classifier.predict(table)

    prob_cols = [f"prob_{c}" for c in FAILURE_LOCATIONS]
    assert list(pred.columns) == ["failure_location", "confidence", *prob_cols, "n_history"]
    assert pred.index.equals(table.index)
    assert np.allclose(pred[prob_cols].sum(axis=1), 1)
    assert (pred["prob_inner_race"] == 0).all()
    assert set(pred["failure_location"]) <= set(TRAINED)
    assert np.allclose(pred["confidence"], pred[prob_cols].max(axis=1))
    # 只预测指定的终点时，结果与预测整张表后取这些行相同
    ends = table.index[[5, 40]]
    pd.testing.assert_frame_equal(classifier.predict(table, ends=ends), pred.loc[ends])


def test_predictions_report_how_many_real_snapshots_each_sequence_has(classifier, rul_predictor):
    # 两个轴承都从第 31 个快照开始：每个轴承的前 9 个终点之前不足 9 个快照，需要补齐
    table = feature_table(seed=1)
    expected = np.tile(np.minimum(np.arange(1, 31), 10), 2)

    for model in (classifier, rul_predictor):
        np.testing.assert_array_equal(model.predict(table)["n_history"], expected)


def test_unsorted_snapshots_are_sorted_so_the_last_row_is_the_latest_snapshot(classifier, rul_predictor):
    table = feature_table(seed=1)
    shuffled = table.sample(frac=1, random_state=0)

    for model in (classifier, rul_predictor):
        # 输出按 (轴承, 快照序号) 排列，结果与传入排好序的表相同
        pd.testing.assert_frame_equal(model.predict(shuffled), model.predict(table))
        one_bearing = model.predict(shuffled[shuffled["bearing_id"] == "Bearing1_4"])
        assert table.loc[one_bearing.index[-1], "snapshot_index"] == 60


def test_empty_snapshot_table_is_reported(classifier, rul_predictor):
    for model in (classifier, rul_predictor):
        with pytest.raises(ValueError, match="快照特征表为空"):
            model.predict(feature_table().iloc[:0])


def test_max_history_predicts_as_if_only_the_latest_snapshots_were_passed(classifier, rul_predictor):
    table = feature_table(seed=1)
    b11 = table[table["bearing_id"] == "Bearing1_1"]
    end = b11.index[b11["snapshot_index"] == 50]
    recent = b11[b11["snapshot_index"].between(48, 50)]

    for model in (classifier, rul_predictor):
        limited = model.predict(table, ends=end, max_history=3)
        assert limited["n_history"].tolist() == [3]
        pd.testing.assert_frame_equal(limited, model.predict(recent, ends=end))


def test_saved_classifier_reloads_with_identical_predictions(classifier, tmp_path):
    table = feature_table(seed=1)

    loaded = SequenceFailureLocationClassifier.load(classifier.save(tmp_path / "model.joblib"))

    pd.testing.assert_frame_equal(loaded.predict(table), classifier.predict(table))
    assert (loaded.model_name, loaded.classes, loaded.seq_len) == ("lstm", TRAINED, 10)


def test_fewer_than_ten_snapshots_predict_as_if_the_first_were_repeated(classifier):
    # 在线诊断时只传入第 31~33 个快照：等价于前面 7 个快照都与第 31 个相同
    table = feature_table(seed=1)
    recent = table[table["bearing_id"] == "Bearing1_1"].head(3)
    padded = pd.concat([recent.iloc[[0] * 7].assign(snapshot_index=range(24, 31)), recent], ignore_index=True)

    pred = classifier.predict(recent)

    assert len(pred) == 3
    assert pred["n_history"].tolist() == [1, 2, 3]
    pd.testing.assert_frame_equal(pred.iloc[[-1]].reset_index(drop=True).drop(columns="n_history"),
                                  classifier.predict(padded).iloc[[-1]].reset_index(drop=True).drop(columns="n_history"))


def test_rul_predictor_gives_ensemble_point_estimate_and_interval_in_minutes(rul_predictor):
    table = feature_table(seed=1)

    pred = rul_predictor.predict(table)

    assert list(pred.columns) == ["rul_norm_pred", "rul_pred_min", "rul_lower_min", "rul_upper_min", "n_history"]
    assert pred.index.equals(table.index)
    assert (pred["rul_lower_min"] <= pred["rul_pred_min"]).all()
    assert (pred["rul_pred_min"] <= pred["rul_upper_min"]).all()
    assert (pred["rul_upper_min"] > pred["rul_lower_min"]).any()  # 3 个网络初始化不同，预测有分歧
    # 点估计为各网络归一化剩余寿命的平均，按 ŷ/(1−ŷ)·Pₜ 换算为分钟
    point, _, _ = rul_predictor.predict_norm(rul_predictor.inputs(table))
    np.testing.assert_allclose(pred["rul_norm_pred"], np.clip(point, 0, 0.99), rtol=1e-6)
    np.testing.assert_allclose(pred["rul_pred_min"], rul_minutes(point, table["snapshot_index"]), rtol=1e-6)


def test_saved_rul_predictor_reloads_with_identical_predictions(rul_predictor, tmp_path):
    table = feature_table(seed=1)

    loaded = SequenceRulPredictor.load(rul_predictor.save(tmp_path / "model_Bearing1_1.joblib"))

    pd.testing.assert_frame_equal(loaded.predict(table), rul_predictor.predict(table))
    assert (loaded.model_name, len(loaded.networks), loaded.quantiles) == ("lstm", 3, (0.1, 0.9))


def test_rul_predictor_without_networks_is_reported(preprocessor):
    with pytest.raises(RuntimeError, match="没有训练好的网络"):
        SequenceRulPredictor("lstm", preprocessor).predict(feature_table())


def test_loading_another_kind_of_model_is_reported(classifier, tmp_path):
    path = classifier.save(tmp_path / "model.joblib")

    with pytest.raises(TypeError, match="SequenceRulPredictor"):
        SequenceRulPredictor.load(path)
