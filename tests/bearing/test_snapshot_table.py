"""S1 轴承部分：快照特征表。"""

import pytest

from idam.bearing.dataset import build_snapshot_table, load_snapshot


def test_snapshots_are_ordered_by_integer_file_name(data_root, write_bearing):
    write_bearing("Bearing1_5")  # 52 个快照，含 2.csv 与 10.csv

    table = build_snapshot_table(data_root, ["Bearing1_5"], progress=(0.0, 1.0))

    assert table["snapshot_index"].tolist() == list(range(1, 53))
    # 第 i 行的数据来自 i.csv（合成信号的水平通道恒为 i）
    assert table["h_mean"].tolist() == [float(i) for i in range(1, 53)]


def test_rows_carry_bearing_labels_and_remaining_life(data_root, write_bearing):
    write_bearing("Bearing1_1")  # 123 个快照，外圈失效

    table = build_snapshot_table(data_root, ["Bearing1_1"], progress=(0.0, 1.0))
    row = table.set_index("snapshot_index").loc[50]

    assert row["bearing_id"] == "Bearing1_1"
    assert row["condition"] == "35Hz12kN"
    assert row["failure_location"] == "outer_race"
    assert row["rul_min"] == 73
    assert row["rul_norm"] == 73 / 123
    assert row["life_progress"] == 50 / 123
    assert table.set_index("snapshot_index").loc[123, "rul_min"] == 0


def test_life_progress_window_is_half_open(data_root, write_bearing):
    write_bearing("Bearing1_1")  # 123 个快照：20% = 24.6，55% = 67.65，70% = 86.1

    train = build_snapshot_table(data_root, ["Bearing1_1"], progress=(0.20, 0.55))
    test = build_snapshot_table(data_root, ["Bearing1_1"], progress=(0.55, 0.70))

    assert train["snapshot_index"].tolist() == list(range(25, 68))
    assert test["snapshot_index"].tolist() == list(range(68, 87))


def test_life_progress_boundary_on_exact_snapshot(data_root, write_bearing):
    write_bearing("Bearing2_4")  # 42 个快照，第 21 个正好处在 50%

    first_half = build_snapshot_table(data_root, ["Bearing2_4"], progress=(0.0, 0.5))
    second_half = build_snapshot_table(data_root, ["Bearing2_4"], progress=(0.5, 1.0))

    assert first_half["snapshot_index"].tolist() == list(range(1, 22))
    assert second_half["snapshot_index"].tolist() == list(range(22, 43))


def test_snapshot_cap_applies_per_bearing(data_root, write_bearing):
    write_bearing("Bearing1_1")  # 20%~55% 内有 43 个快照
    write_bearing("Bearing1_5")  # 20%~55% 内有 18 个快照（11 ~ 28）

    table = build_snapshot_table(
        data_root, ["Bearing1_1", "Bearing1_5"], progress=(0.20, 0.55), max_snapshots=20
    )

    counts = table["bearing_id"].value_counts()
    assert counts["Bearing1_1"] == 20
    assert counts["Bearing1_5"] == 18  # 不足上限时全部保留
    capped = table[table["bearing_id"] == "Bearing1_1"]["snapshot_index"]
    assert capped.is_unique and capped.is_monotonic_increasing
    assert capped.between(25, 67).all()
    # 抽样均匀覆盖整个区间，而不是只取前 20 个
    assert capped.iloc[0] == 25 and capped.iloc[-1] == 67


def test_missing_bearing_directory_is_reported(data_root, write_bearing):
    write_bearing("Bearing1_1")

    with pytest.raises(FileNotFoundError, match="Bearing1_2"):
        build_snapshot_table(data_root, ["Bearing1_1", "Bearing1_2"], progress=(0.2, 0.55))


def test_incomplete_bearing_directory_is_reported(data_root, write_bearing):
    write_bearing("Bearing1_5", n_snapshots=40)  # 元数据为 52 个快照

    with pytest.raises(ValueError, match="Bearing1_5"):
        build_snapshot_table(data_root, ["Bearing1_5"], progress=(0.2, 0.55))


def test_unknown_bearing_id_is_reported(data_root):
    with pytest.raises(KeyError, match="Bearing9_9"):
        build_snapshot_table(data_root, ["Bearing9_9"], progress=(0.2, 0.55))


def test_load_snapshot_returns_raw_two_channel_signal(data_root, write_bearing):
    write_bearing("Bearing1_5")

    signal = load_snapshot(data_root, "Bearing1_5", 10)

    assert signal.shape == (256, 2)
    assert (signal[:, 0] == 10).all() and (signal[:, 1] == -10).all()
    with pytest.raises(ValueError, match="1 ~ 52"):
        load_snapshot(data_root, "Bearing1_5", 53)
