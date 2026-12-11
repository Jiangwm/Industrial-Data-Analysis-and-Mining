"""测试用的合成轴承数据。所有数据在临时目录中生成，不依赖本地数据集。"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from idam.bearing.metadata import BEARINGS

N_SAMPLES = 256  # 合成快照的点数，远小于真实的 32768 点，保证测试速度
HEADER = "Horizontal_vibration_signals,Vertical_vibration_signals"


def _write_snapshot(path: Path, horizontal: np.ndarray, vertical: np.ndarray) -> None:
    np.savetxt(path, np.column_stack([horizontal, vertical]), delimiter=",", header=HEADER, comments="")


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    root = tmp_path / "XJTU-SY"
    root.mkdir()
    return root


@pytest.fixture
def write_bearing(data_root: Path) -> Callable[..., Path]:
    """在 data_root/<工况>/<轴承>/ 下写 1.csv ~ N.csv，N 默认取元数据中的总寿命。

    默认第 i 个快照的水平通道恒为 i、竖直通道恒为 -i，便于从特征表反查行与文件的对应关系。
    传入 signal(i) -> (水平, 竖直) 可自定义每个快照的信号。
    """

    def write(bearing_id: str, n_snapshots: int | None = None, signal=None) -> Path:
        meta = BEARINGS[bearing_id]
        n = meta.lifetime_min if n_snapshots is None else n_snapshots
        bearing_dir = data_root / meta.condition / bearing_id
        bearing_dir.mkdir(parents=True)
        ones = np.ones(N_SAMPLES)
        for i in range(1, n + 1):
            h, v = (ones * i, ones * -i) if signal is None else signal(i)
            _write_snapshot(bearing_dir / f"{i}.csv", h, v)
        return bearing_dir

    return write
