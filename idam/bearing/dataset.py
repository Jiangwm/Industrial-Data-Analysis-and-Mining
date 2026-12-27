"""轴承数据集接口：按轴承和寿命进度读取快照，生成快照特征表。"""

from collections.abc import Iterable
import math
from pathlib import Path

import numpy as np
import pandas as pd

from idam.bearing.features import channel_features
from idam.bearing.metadata import CHANNELS, FS, Bearing, get_bearing


def _snapshot_paths(data_root: Path, bearing: Bearing) -> dict[int, Path]:
    """返回 {快照序号: CSV 路径}，并检查目录存在且恰好含 1.csv ~ N.csv（N 为元数据中的总寿命）。

    快照序号取文件名的整数值，避免字典序把 10.csv 排在 2.csv 之前。
    """
    bearing_dir = data_root / bearing.condition / bearing.bearing_id
    if not bearing_dir.is_dir():
        raise FileNotFoundError(
            f"缺少轴承目录 {bearing.bearing_id}：{bearing_dir}。"
            f"请确认已下载工况 {bearing.condition} 的数据，或改用只含本地轴承的划分方案。"
        )
    paths: dict[int, Path] = {}
    for path in bearing_dir.glob("*.csv"):
        if not path.stem.isdigit():
            raise ValueError(f"{bearing.bearing_id} 中的快照文件名不是整数：{path.name}")
        paths[int(path.stem)] = path
    expected = set(range(1, bearing.lifetime_min + 1))
    if set(paths) != expected:
        missing = sorted(expected - set(paths))
        extra = sorted(set(paths) - expected)
        raise ValueError(
            f"{bearing.bearing_id} 应有 1.csv ~ {bearing.lifetime_min}.csv 共 {bearing.lifetime_min} 个快照，"
            f"实际 {len(paths)} 个；缺少 {missing[:5]}{'…' if len(missing) > 5 else ''}，"
            f"多出 {extra[:5]}{'…' if len(extra) > 5 else ''}"
        )
    return dict(sorted(paths.items()))


def _load_snapshot(path: Path) -> np.ndarray:
    return pd.read_csv(path).to_numpy(dtype=np.float64)


def load_snapshot(data_root: str | Path, bearing_id: str, snapshot_index: int) -> np.ndarray:
    """读取一个快照的原始信号，返回形状 (点数, 2) 的数组，两列依次为水平、竖直通道。"""
    bearing = get_bearing(bearing_id)
    if not 1 <= snapshot_index <= bearing.lifetime_min:
        raise ValueError(f"{bearing_id} 的快照序号应在 1 ~ {bearing.lifetime_min} 之间，实际为 {snapshot_index}")
    paths = _snapshot_paths(Path(data_root), bearing)
    return _load_snapshot(paths[snapshot_index])


def _indices_in_progress(lifetime: int, progress: tuple[float, float]) -> range:
    """寿命进度区间 (lo, hi] 内的快照序号。第 i 个快照的寿命进度为 i / lifetime。

    左开右闭保证相邻区间（如 20%~55% 与 55%~70%）不重叠也不遗漏。
    round 消除 0.29 * 100 = 28.999... 这类浮点误差。
    """
    lo, hi = progress
    first = math.floor(round(lo * lifetime, 9)) + 1
    last = math.floor(round(hi * lifetime, 9))
    return range(max(first, 1), min(last, lifetime) + 1)


def snapshot_features(signal: np.ndarray) -> dict[str, float]:
    """一个快照（形状 (点数, 2)，见 load_snapshot）两个通道的全部特征，列名为 h_<特征>、v_<特征>。"""
    return {
        f"{channel}_{name}": value
        for col, channel in enumerate(CHANNELS)
        for name, value in channel_features(signal[:, col], FS).items()
    }


def _snapshot_row(bearing: Bearing, index: int, path: Path, with_features: bool = True) -> dict:
    n = bearing.lifetime_min
    row = {
        "bearing_id": bearing.bearing_id,
        "condition": bearing.condition,
        "snapshot_index": index,
        "life_progress": index / n,
        "failure_location": bearing.failure_location,
        "rul_min": n - index,
        "rul_norm": (n - index) / n,
    }
    if not with_features:
        return row
    return row | snapshot_features(_load_snapshot(path))


def _evenly_spaced(indices: range, max_snapshots: int | None) -> list[int]:
    """超过上限时在区间内等间隔抽取，保留首尾快照。"""
    if max_snapshots is None or len(indices) <= max_snapshots:
        return list(indices)
    positions = np.linspace(0, len(indices) - 1, max_snapshots).round().astype(int)
    return [indices[p] for p in positions]


def check_bearing_data(data_root: str | Path, bearing_ids: Iterable[str]) -> list[dict[int, Path]]:
    """检查各轴承目录存在且快照齐全，按顺序返回每个轴承的 {快照序号: CSV 路径}。

    Raises:
        KeyError: 轴承编号不在元数据表中。
        FileNotFoundError: 缺少轴承目录。
        ValueError: 快照文件名不是整数，或快照数与元数据中的总寿命不符。
    """
    return [_snapshot_paths(Path(data_root), get_bearing(bearing_id)) for bearing_id in bearing_ids]


def build_snapshot_table(
    data_root: str | Path,
    bearing_ids: Iterable[str],
    progress: tuple[float, float],
    max_snapshots: int | None = None,
    with_features: bool = True,
) -> pd.DataFrame:
    """生成快照特征表，每行一个快照。

    Args:
        data_root: XJTU-SY 数据根目录，其下为 <工况>/<轴承>/<序号>.csv。
        bearing_ids: 轴承编号，如 ["Bearing1_1", "Bearing1_2"]。
        progress: 寿命进度区间 (lo, hi]，取值 0~1；第 i 个快照的寿命进度为 i / 总寿命。
        max_snapshots: 每个轴承最多保留的快照数，超过时在区间内等间隔抽取；None 表示不限。
        with_features: False 时不读取信号、不提取特征，只返回快照的标签列（如 1D-CNN 自己读取原始信号）。

    Returns:
        列依次为 bearing_id、condition、snapshot_index、life_progress、failure_location、
        rul_min（剩余寿命，分钟）、rul_norm（归一化剩余寿命），以及 h_*/v_* 两通道特征。
    """
    lo, hi = progress
    if not 0.0 <= lo < hi <= 1.0:
        raise ValueError(f"寿命进度区间应满足 0 <= lo < hi <= 1，实际为 {progress}")
    if max_snapshots is not None and max_snapshots < 1:
        raise ValueError(f"快照上限应为正整数，实际为 {max_snapshots}")

    # 先检查全部轴承目录再提取特征，缺数据时尽早报错
    bearings = [get_bearing(bearing_id) for bearing_id in bearing_ids]
    snapshot_paths = check_bearing_data(data_root, [b.bearing_id for b in bearings])

    rows = []
    for bearing, paths in zip(bearings, snapshot_paths):
        selected = _evenly_spaced(_indices_in_progress(bearing.lifetime_min, progress), max_snapshots)
        rows.extend(_snapshot_row(bearing, index, paths[index], with_features) for index in selected)
    return pd.DataFrame(rows)
