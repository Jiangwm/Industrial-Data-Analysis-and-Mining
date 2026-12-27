"""S3 产线模拟器：固定种子可复现、每张图片只用一次、各机台同时生产，以及 3 号机台后半段集中出现划痕。

图片表为合成的 DataFrame（每类 45 张，与真实测试集的规模相同），不读取图片文件。
"""

from datetime import datetime, timedelta

import pandas as pd
import pytest

from idam.neu.dataset import build_split_table
from idam.neu.metadata import CLASS_NAMES
from idam.neu.quality import DefectInjection, LineSettings, ProductionLine, line_images, schedule, second_half_from

START = datetime(2026, 12, 28, 8, 0)


def images(n_per_class: int = 45) -> pd.DataFrame:
    return pd.DataFrame([
        {"image_id": f"{name}_{i}", "defect_class": name, "det_image": f"IMAGES/{name}_{i}.jpg"}
        for name in CLASS_NAMES for i in range(1, n_per_class + 1)
    ])


def settings(**kwargs) -> LineSettings:
    return LineSettings(**{"n_machines": 4, "seed": 42, "start_time": START, "interval_s": 60.0} | kwargs)


def shares(pieces, defect_class: str = "scratches") -> pd.DataFrame:
    table = ProductionLine(pieces, settings()).schedule_table()
    table["hit"] = table["true_class"] == defect_class
    return table.groupby(["machine_id", "half"])["hit"].mean().unstack()


def test_schedule_is_reproducible_with_a_fixed_seed():
    table = images()

    first, second = schedule(table, settings()), schedule(table, settings())
    shuffled = schedule(table.sample(frac=1, random_state=7), settings())   # 与输入的行顺序无关
    other = schedule(table, settings(seed=43))

    assert first == second == shuffled
    assert [p.image_id for p in other] != [p.image_id for p in first]


def test_every_image_is_used_once_and_machines_produce_in_parallel():
    pieces = schedule(images(), settings())

    assert sorted(p.image_id for p in pieces) == sorted(images()["image_id"])
    assert [p.piece_id for p in pieces] == list(range(1, 271))
    counts = pd.Series([p.machine_id for p in pieces]).value_counts().sort_index().to_dict()
    assert counts == {1: 68, 2: 68, 3: 67, 4: 67}   # 270 = 67 × 4 + 2，最后一轮只有 1、2 号机台
    for p in pieces:
        assert p.machine_seq == (p.piece_id - 1) // 4 + 1
        assert p.timestamp == START + timedelta(minutes=p.machine_seq - 1)   # 同一轮各机台同时生产
        assert p.true_class == p.image_id.rsplit("_", 1)[0]
    assert pieces[4].machine_id == 1 and pieces[4].timestamp == START + timedelta(minutes=1)


def test_scratches_are_concentrated_on_machine_3_in_the_second_half():
    pieces = schedule(images(), settings())   # 默认注入：3 号机台，后半段 60% 的时位放划痕

    share = shares(pieces)
    assert second_half_from(270, settings()) == 35   # 68 轮，第 35 件起为后半段
    second_half_m3 = [p for p in pieces if p.machine_id == 3 and p.machine_seq >= 35]
    assert len(second_half_m3) == 33
    assert sum(p.true_class == "scratches" for p in second_half_m3) >= 20   # round(0.6 × 33) 个时位预先放入划痕
    assert share.loc[3, "second"] >= 0.6
    assert share.loc[3, "second"] > share.loc[3, "first"] + 0.4
    others = share.drop(index=3)
    assert share.loc[3, "second"] > others.to_numpy().max() + 0.3


def test_without_injection_machine_3_has_no_extra_scratches():
    injected = shares(schedule(images(), settings()))
    plain = shares(schedule(images(), settings(injection=None)))

    assert plain.loc[3, "second"] < 0.4 and injected.loc[3, "second"] > plain.loc[3, "second"] + 0.3


def test_injection_needs_enough_images_of_the_class():
    # 235 张图片 → 59 轮，3 号机台后半段 29 个时位，需要 round(0.6 × 29) = 17 张划痕
    with pytest.raises(ValueError, match="29 个时位.*需要 17 张 scratches.*只有 10 张"):
        schedule(pd.concat([images().query("defect_class != 'scratches'"), images(10).query("defect_class == 'scratches'")]),
                 settings())


@pytest.mark.parametrize("kwargs, message", [
    ({"injection": DefectInjection(machine_id=5)}, "超出机台数"),
    ({"n_machines": 0}, "n_machines"),
    ({"interval_s": 0}, "interval_s"),
])
def test_invalid_line_settings_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        settings(**kwargs)


def test_unknown_injection_class_is_rejected():
    with pytest.raises(ValueError, match="缺陷类别"):
        DefectInjection(defect_class="划痕")


def test_line_hands_out_batches_in_time_order():
    line = ProductionLine.from_images(images(), settings())

    assert line.peek(3) == list(line.pieces[:3]) and line.position == 0
    batches = []
    while not line.done:
        batches.append(line.next_batch(8))
    assert [len(b) for b in batches] == [8] * 33 + [6]
    assert [p for b in batches for p in b] == list(line.pieces)
    assert line.next_batch(8) == [] and line.remaining == 0
    line.seek(10)
    assert line.next_batch(1)[0].piece_id == 11
    line.reset()
    assert line.position == 0
    with pytest.raises(ValueError):
        line.seek(271)


def test_settings_from_config_section():
    section = {"n_machines": 3, "seed": 7, "start_time": "2026-12-28 09:30:00", "interval_s": 30,
               "injection": {"machine_id": 2, "defect_class": "patches", "start_fraction": 0.25, "share": 0.5}}

    line = LineSettings.from_config(section)

    assert (line.n_machines, line.seed, line.start_time, line.interval_s) == (3, 7, datetime(2026, 12, 28, 9, 30), 30.0)
    assert line.injection == DefectInjection(2, "patches", 0.25, 0.5)
    assert LineSettings.from_config({"start_time": datetime(2026, 1, 1)}).injection is None


def test_line_images_are_the_test_subset_of_the_shared_split(write_neu):
    root = write_neu(n_per_class=20)
    split = build_split_table(root / "NEU-CLS", root / "NEU-DET")

    table = line_images(split)

    assert list(table.columns) == ["image_id", "defect_class", "det_image"]
    assert set(table["image_id"]) == set(split.loc[split["subset"] == "test", "image_id"])
    assert len(table) == 18 and all(path.is_file() for path in table["det_image"])
