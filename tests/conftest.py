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


def _bearing_writer(data_root: Path) -> Callable[..., Path]:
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


@pytest.fixture
def write_bearing(data_root: Path) -> Callable[..., Path]:
    """在 data_root/<工况>/<轴承>/ 下写 1.csv ~ N.csv，N 默认取元数据中的总寿命。

    默认第 i 个快照的水平通道恒为 i、竖直通道恒为 -i，便于从特征表反查行与文件的对应关系。
    传入 signal(i) -> (水平, 竖直) 可自定义每个快照的信号。
    """
    return _bearing_writer(data_root)


@pytest.fixture(scope="module")
def module_data_root(tmp_path_factory) -> Path:
    """同一测试模块内共用的数据目录：数据只写一次，供多个只读取数据的测试使用。"""
    return tmp_path_factory.mktemp("XJTU-SY")


@pytest.fixture(scope="module")
def module_write_bearing(module_data_root: Path) -> Callable[..., Path]:
    """同 write_bearing，写到 module_data_root。"""
    return _bearing_writer(module_data_root)


@pytest.fixture
def neu_root(tmp_path: Path) -> Path:
    root = tmp_path / "NEU"
    (root / "NEU-CLS").mkdir(parents=True)
    (root / "NEU-DET" / "IMAGES").mkdir(parents=True)
    (root / "NEU-DET" / "ANNOTATIONS").mkdir(parents=True)
    return root


VOC_TEMPLATE = """<annotation>
\t<folder>xx</folder>
\t<filename>{stem}.jpg</filename>
\t<size><width>200</width><height>200</height><depth>1</depth></size>
{objects}</annotation>
"""
VOC_OBJECT = """\t<object>
\t\t<name>{name}</name>
\t\t<bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox>
\t</object>
"""


@pytest.fixture
def write_neu(neu_root: Path) -> Callable[..., Path]:
    """生成合成 NEU 数据：每类 n 张 CLS 灰度 .bmp 和同编号的 DET .jpg + VOC .xml。

    CLS 文件名为 <缩写>_<编号>.bmp，DET 为 <全称>_<编号>.jpg/.xml，与真实数据一致。
    每张 DET 图默认 1 个框 (1, 1, 100, 50)，类别同文件名。
    """
    from PIL import Image

    from idam.neu.metadata import DEFECT_CLASSES

    def write(n_per_class: int = 20, classes=None) -> Path:
        classes = DEFECT_CLASSES if classes is None else classes
        for defect in classes:
            for number in range(1, n_per_class + 1):
                gray = Image.new("L", (16, 16), color=number % 256)
                gray.save(neu_root / "NEU-CLS" / f"{defect.cls_prefix}_{number}.bmp")
                stem = f"{defect.name}_{number}"
                gray.convert("RGB").save(neu_root / "NEU-DET" / "IMAGES" / f"{stem}.jpg")
                obj = VOC_OBJECT.format(name=defect.name, x1=1, y1=1, x2=100, y2=50)
                (neu_root / "NEU-DET" / "ANNOTATIONS" / f"{stem}.xml").write_text(
                    VOC_TEMPLATE.format(stem=stem, objects=obj), encoding="utf-8"
                )
        return neu_root

    return write
