"""S1 轴承部分：划分方案。"""

import pytest

from idam.bearing.metadata import BEARINGS
from idam.bearing.splits import build_split_table, get_split_scheme

CONDITION_1 = ["Bearing1_1", "Bearing1_2", "Bearing1_3", "Bearing1_4", "Bearing1_5"]


def snapshot_keys(table) -> set[tuple[str, int]]:
    return set(zip(table["bearing_id"], table["snapshot_index"]))


def test_fixed_bearing_split_follows_adr_0001():
    scheme = get_split_scheme("fixed_bearing")

    assert set(scheme.test_bearings) == {"Bearing1_2", "Bearing1_5", "Bearing2_3", "Bearing3_4", "Bearing3_5"}
    assert not set(scheme.train_bearings) & set(scheme.test_bearings)
    assert set(scheme.train_bearings) | set(scheme.test_bearings) == set(BEARINGS)
    assert scheme.train_progress == (0.20, 0.55)
    assert scheme.test_progress == (0.55, 0.70)
    assert scheme.train_max_snapshots == 200


def test_within_bearing_time_split_uses_condition_1_windows():
    scheme = get_split_scheme("within_bearing_time")

    assert list(scheme.train_bearings) == CONDITION_1
    assert list(scheme.test_bearings) == CONDITION_1
    assert scheme.train_progress == (0.20, 0.55)
    assert scheme.test_progress == (0.55, 0.70)


def test_unknown_split_scheme_is_reported():
    with pytest.raises(KeyError, match="no_such_split"):
        get_split_scheme("no_such_split")


def test_split_table_marks_subsets_without_overlap(data_root, write_bearing):
    for bearing_id in CONDITION_1:
        write_bearing(bearing_id)

    table = build_split_table(data_root, get_split_scheme("within_bearing_time"))

    train = table[table["subset"] == "train"]
    test = table[table["subset"] == "test"]
    assert set(train["bearing_id"]) == set(test["bearing_id"]) == set(CONDITION_1)
    assert train["life_progress"].between(0.20, 0.55, inclusive="right").all()
    assert test["life_progress"].between(0.55, 0.70, inclusive="right").all()
    assert not snapshot_keys(train) & snapshot_keys(test)
    # Bearing1_1（123 个快照）：训练 25~67，测试 68~86
    bearing_1_1 = table[table["bearing_id"] == "Bearing1_1"]
    assert bearing_1_1[bearing_1_1["subset"] == "train"]["snapshot_index"].tolist() == list(range(25, 68))
    assert bearing_1_1[bearing_1_1["subset"] == "test"]["snapshot_index"].tolist() == list(range(68, 87))


def test_split_table_test_progress_can_be_overridden(data_root, write_bearing):
    for bearing_id in CONDITION_1:
        write_bearing(bearing_id)

    # 剩余寿命任务在测试轴承 55%~100% 上评估，训练部分不变
    table = build_split_table(data_root, get_split_scheme("within_bearing_time"), test_progress=(0.55, 1.0))

    bearing_1_1 = table[table["bearing_id"] == "Bearing1_1"]
    assert bearing_1_1[bearing_1_1["subset"] == "train"]["snapshot_index"].tolist() == list(range(25, 68))
    assert bearing_1_1[bearing_1_1["subset"] == "test"]["snapshot_index"].tolist() == list(range(68, 124))


def test_fixed_split_on_condition_1_only_data_is_reported(data_root, write_bearing):
    for bearing_id in CONDITION_1:
        write_bearing(bearing_id)

    with pytest.raises(FileNotFoundError, match="Bearing2_1"):
        build_split_table(data_root, get_split_scheme("fixed_bearing"))
