"""1D-CNN 失效部位分类：快照切片、快照内投票、网络输出、保存与加载、按划分方案构造片段数据集。"""

import numpy as np
import pandas as pd
import pytest
import torch

from idam.bearing.cnn import (
    Cnn1d, CnnFailureLocationClassifier, cnn_snapshot_table, load_signals, segment_snapshot, vote,
)
from idam.bearing.metadata import FAILURE_LOCATIONS
from idam.bearing.preprocessing import compute_health_baselines
from idam.bearing.splits import build_split_table, get_split_scheme


def ramp_snapshot(n: int = 32768) -> np.ndarray:
    """水平通道为 0, 1, 2, …，竖直通道为其相反数，便于从片段反查在快照中的位置。"""
    h = np.arange(n, dtype=np.float64)
    return np.column_stack([h, -h])


# ---------- 快照切片 ----------


def test_snapshot_is_cut_into_non_overlapping_2x2560_segments():
    segments = segment_snapshot(ramp_snapshot(), segment_length=2560)

    # 32768 // 2560 = 12 段，末尾不足一段的 2048 个点丢弃
    assert segments.shape == (12, 2, 2560)
    assert segments[0, 0, 0] == 0 and segments[0, 0, -1] == 2559
    assert segments[1, 0, 0] == 2560
    assert segments[11, 0, -1] == 30719
    np.testing.assert_array_equal(segments[:, 1], -segments[:, 0])


def test_stride_shorter_than_segment_gives_overlapping_segments():
    segments = segment_snapshot(ramp_snapshot(), segment_length=2560, stride=1280)

    # (32768 - 2560) // 1280 + 1 = 24 段，相邻两段重叠一半
    assert segments.shape == (24, 2, 2560)
    assert segments[1, 0, 0] == 1280
    assert segments[23, 0, -1] == 31999


def test_snapshot_shorter_than_one_segment_is_rejected():
    with pytest.raises(ValueError, match="2560"):
        segment_snapshot(ramp_snapshot(2000), segment_length=2560)


# ---------- 快照内投票 ----------


def test_vote_averages_segment_probabilities_within_each_snapshot():
    proba = np.array([
        [0.9, 0.1], [0.4, 0.6], [0.4, 0.6],  # 快照 0：多数段判为第 2 类，但平均概率第 1 类更高
        [0.2, 0.8], [0.3, 0.7],              # 快照 1
    ])

    voted = vote(proba, snapshot_ids=[0, 0, 0, 1, 1])

    np.testing.assert_allclose(voted, [[1.7 / 3, 1.3 / 3], [0.25, 0.75]])
    assert voted.argmax(axis=1).tolist() == [0, 1]


def test_vote_keeps_snapshot_order_when_segments_are_interleaved():
    voted = vote(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]), snapshot_ids=[1, 0, 1])

    np.testing.assert_allclose(voted, [[0.0, 1.0], [1.0, 0.0]])


# ---------- 网络 ----------


@pytest.mark.parametrize("segment_length", [2560, 256])
def test_network_maps_a_batch_of_segments_to_one_logit_per_class(segment_length):
    model = Cnn1d(n_classes=3).eval()

    with torch.no_grad():
        logits = model(torch.randn(4, 2, segment_length))

    assert logits.shape == (4, 3)
    assert torch.isfinite(logits).all()


# ---------- 预测器：原始快照 → 失效部位、置信度、四类概率 ----------

TRAINED = ("outer_race", "cage", "compound")  # 工况 1 没有内圈失效的轴承
BASELINES = pd.DataFrame({"h_rms": [1.0, 2.0], "v_rms": [0.5, 1.5]}, index=["Bearing1_1", "Bearing1_4"])


def random_snapshots(n: int, n_points: int = 1024, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(n_points, 2)) for _ in range(n)]


@pytest.fixture
def predictor():
    torch.manual_seed(0)
    return CnnFailureLocationClassifier(TRAINED, BASELINES, segment_length=256)


def test_predict_gives_failure_location_confidence_and_all_four_probabilities(predictor):
    pred = predictor.predict(random_snapshots(5), ["Bearing1_1"] * 3 + ["Bearing1_4"] * 2)

    prob_cols = [f"prob_{c}" for c in FAILURE_LOCATIONS]
    assert list(pred.columns) == ["failure_location", "confidence", *prob_cols]
    assert len(pred) == 5
    assert np.allclose(pred[prob_cols].sum(axis=1), 1)
    # 训练中没有的内圈概率为 0，预测只会落在训练过的类别
    assert (pred["prob_inner_race"] == 0).all()
    assert set(pred["failure_location"]) <= set(TRAINED)
    assert pred["confidence"].between(0, 1).all()
    assert np.allclose(pred["confidence"], pred[prob_cols].max(axis=1))


def test_saved_predictor_reloads_with_identical_predictions(predictor, tmp_path):
    snapshots = random_snapshots(4)

    loaded = CnnFailureLocationClassifier.load(predictor.save(tmp_path / "best.pt"))

    pd.testing.assert_frame_equal(loaded.predict(snapshots, "Bearing1_1"), predictor.predict(snapshots, "Bearing1_1"))
    pd.testing.assert_frame_equal(loaded.predict(snapshots, "Bearing1_4"), predictor.predict(snapshots, "Bearing1_4"))
    assert loaded.classes == TRAINED
    assert loaded.segment_length == 256


def test_new_bearing_is_normalized_by_its_own_health_baseline(predictor):
    snapshots = random_snapshots(3)
    # 新轴承 Bearing1_2：两通道信号分别是 Bearing1_1 的 4 倍、6 倍，健康基线 RMS 也同样放大
    louder = [s * [4.0, 6.0] for s in snapshots]

    with pytest.raises(KeyError, match="Bearing1_2"):
        predictor.predict(louder, "Bearing1_2")
    own = pd.DataFrame({"h_rms": [4.0], "v_rms": [3.0]}, index=["Bearing1_2"])
    pd.testing.assert_frame_equal(
        predictor.predict(louder, "Bearing1_2", baselines=own), predictor.predict(snapshots, "Bearing1_1")
    )


# ---------- 按划分方案构造片段数据集（合成数据） ----------

CONDITION_1 = ("Bearing1_1", "Bearing1_2", "Bearing1_3", "Bearing1_4", "Bearing1_5")


def alternating(i: int):
    """第 i 个快照有 512 个点：水平通道 +i、−i 交替，竖直通道 −2i、+2i 交替，两通道 RMS 分别为 i、2i。"""
    sign = np.where(np.arange(512) % 2 == 0, 1.0, -1.0)
    return i * sign, -2 * i * sign


@pytest.fixture
def condition_1(data_root, write_bearing):
    for bearing_id in CONDITION_1:
        write_bearing(bearing_id, signal=alternating)
    return data_root


def _keys(table: pd.DataFrame) -> set[tuple[str, int]]:
    return set(zip(table["bearing_id"], table["snapshot_index"]))


def test_cnn_uses_the_baseline_split_and_validates_on_the_latest_training_snapshots(condition_1):
    scheme = get_split_scheme("within_bearing_time")

    table = cnn_snapshot_table(condition_1, scheme, val_fraction=0.2)

    # 训练 + 验证恰好是随机森林 / SVM 的训练快照，测试快照也相同
    baseline = build_split_table(condition_1, scheme)
    assert _keys(table[table["subset"] != "test"]) == _keys(baseline[baseline["subset"] == "train"])
    assert _keys(table[table["subset"] == "test"]) == _keys(baseline[baseline["subset"] == "test"])
    # Bearing1_1（123 个快照）：20%~55% 为第 25~67 个，其中最晚的 20%（9 个）作验证；55%~70% 为第 68~86 个
    b11 = table[table["bearing_id"] == "Bearing1_1"]
    assert b11.loc[b11["subset"] == "train", "snapshot_index"].tolist() == list(range(25, 59))
    assert b11.loc[b11["subset"] == "val", "snapshot_index"].tolist() == list(range(59, 68))
    assert b11.loc[b11["subset"] == "test", "snapshot_index"].tolist() == list(range(68, 87))
    # 5 个轴承训练窗口各 43、56、55、43、18 个快照，验证取 9 + 11 + 11 + 9 + 4 个
    assert table["subset"].value_counts().to_dict() == {"train": 171, "test": 93, "val": 44}


def test_segments_are_read_from_csv_and_divided_by_the_health_baseline_rms(condition_1):
    table = cnn_snapshot_table(condition_1, get_split_scheme("within_bearing_time"), val_fraction=0.2)
    rows = table[(table["bearing_id"] == "Bearing1_5") & (table["subset"] == "test")]  # 55%~70%：第 29~36 个
    clf = CnnFailureLocationClassifier(["compound"], compute_health_baselines(condition_1, ["Bearing1_5"]), segment_length=256)
    signals = load_signals(condition_1, rows)

    x, snapshot_ids = clf.segments(signals, rows["bearing_id"])

    # 每个快照 512 个点，不重叠切成 2 段
    assert x.shape == (16, 2, 256) and x.dtype == np.float32
    assert snapshot_ids.tolist() == [i for i in range(8) for _ in range(2)]
    # 前 10% 为第 1~5 个快照，健康基线 RMS：水平 3、竖直 6。第 30 个快照归一化后为 ±10、∓10
    np.testing.assert_allclose(x[2, 0, :4], [10, -10, 10, -10])
    np.testing.assert_allclose(x[2, 1, :4], [-10, 10, -10, 10])
    # 训练时用更小的步长：(512 − 256) // 128 + 1 = 3 段
    assert clf.segments(signals, rows["bearing_id"], stride=128)[0].shape == (24, 2, 256)
