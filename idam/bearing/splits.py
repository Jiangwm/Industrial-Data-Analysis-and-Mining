"""轴承数据的划分方案（见 docs/adr/0001-failure-location-labels-and-fixed-bearing-split.md）。

- fixed_bearing：ADR-0001 的固定轴承划分，补齐工况 2、3 数据后使用，报告结论以它为准。
- fixed_bearing_c12：只有工况 1、2 数据时的临时方案（ADR-0003），即 fixed_bearing 去掉工况 3 的 5 个轴承，
  用来在工况 3 到位前跑通固定划分的流程；训练集没有复合故障、测试集没有内圈，结果不作为结论。
- within_bearing_time：只有工况 1 数据时的临时方案，同一轴承内按寿命进度划分，测试结果偏乐观。
"""

from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd

from idam.bearing.dataset import build_snapshot_table, check_bearing_data
from idam.bearing.metadata import BEARINGS, CONDITIONS


@dataclass(frozen=True)
class SplitScheme:
    name: str
    train_bearings: tuple[str, ...]
    test_bearings: tuple[str, ...]
    train_progress: tuple[float, float]  # 寿命进度区间 (lo, hi]
    test_progress: tuple[float, float]
    train_max_snapshots: int | None  # 每个训练轴承的快照上限


_FIXED_TEST = ("Bearing1_2", "Bearing1_5", "Bearing2_3", "Bearing3_4", "Bearing3_5")


def _in_conditions(bearings: tuple[str, ...], numbers: tuple[int, ...]) -> tuple[str, ...]:
    return tuple(b for b in bearings if CONDITIONS[BEARINGS[b].condition].number in numbers)


_FIXED = SplitScheme(
    name="fixed_bearing",
    train_bearings=tuple(b for b in BEARINGS if b not in _FIXED_TEST),
    test_bearings=_FIXED_TEST,
    train_progress=(0.20, 0.55),
    test_progress=(0.55, 0.70),
    train_max_snapshots=200,
)
_CONDITION_1 = _in_conditions(tuple(BEARINGS), (1,))

SPLIT_SCHEMES: dict[str, SplitScheme] = {
    s.name: s
    for s in (
        _FIXED,
        replace(
            _FIXED,
            name="fixed_bearing_c12",
            train_bearings=_in_conditions(_FIXED.train_bearings, (1, 2)),
            test_bearings=_in_conditions(_FIXED.test_bearings, (1, 2)),
        ),
        SplitScheme(
            name="within_bearing_time",
            train_bearings=_CONDITION_1,
            test_bearings=_CONDITION_1,
            train_progress=(0.20, 0.55),
            test_progress=(0.55, 0.70),
            train_max_snapshots=200,
        ),
    )
}


def get_split_scheme(name: str) -> SplitScheme:
    try:
        return SPLIT_SCHEMES[name]
    except KeyError:
        raise KeyError(f"未知的划分方案 {name!r}，可选：{', '.join(SPLIT_SCHEMES)}") from None


def mark_validation(table: pd.DataFrame, val_fraction: float) -> pd.DataFrame:
    """返回 table 的副本：每个轴承 subset 为 "train" 的快照中时间最晚的 val_fraction（四舍五入，至少留 1 个
    训练快照）改为 "val"。

    验证集只用于选最优 epoch。取最晚的一段而不随机抽取：相邻快照高度相似，随机抽出的验证快照前后都有
    训练快照；最晚的一段在时间上也最接近测试窗口。1D-CNN 与 RNN / LSTM 分类共用。
    """
    if not 0 <= val_fraction < 1:
        raise ValueError(f"验证比例应在 [0, 1) 内，实际为 {val_fraction}")
    table = table.copy()
    train = table[table["subset"] == "train"]
    for _, rows in train.groupby("bearing_id"):
        n_val = min(int(val_fraction * len(rows) + 0.5), len(rows) - 1)
        if n_val > 0:
            table.loc[rows.sort_values("snapshot_index").index[-n_val:], "subset"] = "val"
    return table


def build_split_table(data_root: str | Path, scheme: SplitScheme, with_features: bool = True) -> pd.DataFrame:
    """按划分方案生成训练、测试快照特征表并纵向拼接，subset 列取 "train" 或 "test"。

    with_features=False 时只返回快照的标签列，不提取特征（见 build_snapshot_table）。
    """
    # 训练、测试一起检查目录，缺任一轴承都在提取特征前报错
    check_bearing_data(data_root, dict.fromkeys(scheme.train_bearings + scheme.test_bearings))
    train = build_snapshot_table(
        data_root, scheme.train_bearings, scheme.train_progress, max_snapshots=scheme.train_max_snapshots,
        with_features=with_features,
    )
    test = build_snapshot_table(data_root, scheme.test_bearings, scheme.test_progress, with_features=with_features)
    return pd.concat(
        [train.assign(subset="train"), test.assign(subset="test")],
        ignore_index=True,
    )
