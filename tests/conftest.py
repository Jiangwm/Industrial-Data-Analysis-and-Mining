"""测试用的合成数据与桩：合成轴承数据、合成 NEU 数据，以及质检服务的桩检测器与手工产线。所有数据在临时目录或内存中
生成，不依赖本地数据集。"""

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from idam.bearing.metadata import BEARINGS
from idam.neu.detector import DetectedBox
from idam.neu.metadata import CLASS_NAMES
from idam.neu.quality import BatchResult, Piece, QualityService, QualitySettings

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


# ---------- 质检服务的桩检测器与手工产线 ----------
# tests/neu（质检服务）与 tests/agents（质检智能体、质检页）共用。不加载模型、不读图片，数据库默认为内存 SQLite。
# conftest 不能被测试模块直接 import（tests 下没有 __init__.py），所以桩与辅助函数通过 fixture 提供：
# box、piece、scripted_detector、truth_detector 与 plant。

QUALITY_START = datetime(2026, 12, 28, 8, 0, 0)


def make_box(defect_class: str, confidence: float = 0.9, x1: float = 10.0, y1: float = 20.0, x2: float = 60.0,
             y2: float = 120.0) -> DetectedBox:
    return DetectedBox(defect_class, confidence, x1, y1, x2, y2)


def make_piece(n: int, machine_id: int = 1, machine_seq: int | None = None, minutes: float | None = None) -> Piece:
    """全线第 n 件：图片编号 img_<n>，时间戳为 QUALITY_START + minutes 分钟（默认 n 分钟），machine_seq 默认为 n。"""
    return Piece(n, machine_id, n if machine_seq is None else machine_seq,
                 QUALITY_START + timedelta(minutes=n if minutes is None else minutes), f"img_{n}", Path(f"img_{n}.jpg"))


class ScriptedDetector:
    """桩检测器：按图片编号（文件名主干）返回预先给定的框，不加载模型、不读图片。

    detect 接受 Detector 协议允许的任何输入，但只认得图片路径或图片编号（质检服务传入的是 Piece.image_path）；
    编号不在 boxes 中的图片返回 default。calls 依次记下收到的图片编号。
    """

    def __init__(self, boxes: Mapping[str, Iterable[DetectedBox]] | None = None, default: Iterable[DetectedBox] = ()):
        self.boxes = {image_id: list(b) for image_id, b in (boxes or {}).items()}
        self.default = list(default)
        unknown = {b.defect_class for b in [*self.default, *(x for v in self.boxes.values() for x in v)]} - set(CLASS_NAMES)
        if unknown:
            raise ValueError(f"未知的缺陷类别 {sorted(unknown)}")
        self.calls: list[str] = []

    def detect(self, image: Any) -> list[DetectedBox]:
        if not isinstance(image, (str, Path)):
            raise TypeError(f"桩检测器只认得图片路径或图片编号，实际为 {type(image).__name__}")
        image_id = Path(image).stem
        self.calls.append(image_id)
        return sorted(self.boxes.get(image_id, self.default), key=lambda b: -b.confidence)


def truth(pairs: Iterable[tuple[str, str]]) -> ScriptedDetector:
    """（图片编号，图片所属缺陷类别）→ 检出 = 图片所属的缺陷类别（一个置信度 0.8 的框）；龟裂图片未检出。"""
    return ScriptedDetector({image_id: [] if name == "crazing" else [make_box(name, 0.8)] for image_id, name in pairs})


class Plant:
    """手工构造的产线：第 n 件（全线件号 n）的时间戳为 QUALITY_START + n 分钟，图片编号为 img_<n>。

    produce((机台, 检出), ...) 依次加入各件并作为一批处理。检出可以是缺陷类别名（一个置信度 0.9 的框）、
    None（未检出缺陷），或框的列表：每项为 DetectedBox，或 make_box 的参数元组，如 ("inclusion", 0.8)。
    """

    def __init__(self, db=":memory:", cause_lookup=None, **settings):
        self.detector = ScriptedDetector()
        self.service = QualityService(self.detector, db, settings=QualitySettings(**settings), cause_lookup=cause_lookup)
        self.queries = self.service.queries
        self.n = 0
        self.seq: dict[int, int] = defaultdict(int)

    def piece(self, machine_id: int, detected=None) -> Piece:
        self.n += 1
        self.seq[machine_id] += 1
        if isinstance(detected, str):
            detected = [detected]
        boxes = [b if isinstance(b, DetectedBox) else make_box(*b) if isinstance(b, tuple) else make_box(b)
                 for b in detected or []]
        piece = make_piece(self.n, machine_id, self.seq[machine_id])
        self.detector.boxes[piece.image_id] = boxes
        return piece

    def produce(self, *specs) -> BatchResult:
        return self.service.process_pieces([self.piece(machine_id, detected) for machine_id, detected in specs])

    def time(self, n: float) -> str:
        """第 n 件的时间戳字符串（与查询输出的格式相同）。"""
        return (QUALITY_START + timedelta(minutes=n)).isoformat(sep=" ", timespec="seconds")


@pytest.fixture
def box():
    """make_box：DetectedBox 的简写，坐标默认 (10, 20, 60, 120)。"""
    return make_box


@pytest.fixture
def piece():
    """make_piece：手工构造一件。"""
    return make_piece


@pytest.fixture
def scripted_detector() -> type[ScriptedDetector]:
    """桩检测器类 ScriptedDetector。"""
    return ScriptedDetector


@pytest.fixture
def truth_detector():
    """truth：检出 = 图片所属缺陷类别的桩检测器（龟裂未检出）。"""
    return truth


@pytest.fixture
def plant():
    """Plant 的工厂：plant(db=..., cause_lookup=..., **QualitySettings 参数)；测试结束时关闭服务。"""
    plants = []

    def make(**kwargs) -> Plant:
        plants.append(Plant(**kwargs))
        return plants[-1]

    yield make
    for p in plants:
        p.service.close()


# ---------- 工艺文件索引的假 embedding ----------
# 不下载、不加载 embedding 模型：字符一元、二元组哈希到固定维度后归一化，相同文本得到相同向量。


class HashEmbedder:
    """假 embedding（Embedder 接口）。calls 记下每次编码的文本条数。"""

    def __init__(self, name: str = "fake-hash", dim: int = 64):
        self.name = name
        self.dim = dim
        self.calls: list[int] = []

    def _vector(self, text: str) -> list[float]:
        import hashlib

        v = np.zeros(self.dim)
        grams = list(text) + [text[i:i + 2] for i in range(len(text) - 1)]
        for g in grams:
            v[int(hashlib.md5(g.encode("utf-8")).hexdigest(), 16) % self.dim] += 1.0
        norm = np.linalg.norm(v)
        return (v / norm if norm else v).tolist()

    def embed_documents(self, texts) -> list[list[float]]:
        self.calls.append(len(texts))
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(1)
        return self._vector(text)


@pytest.fixture
def fake_embedder() -> HashEmbedder:
    return HashEmbedder()


@pytest.fixture
def process_index(tmp_path, fake_embedder):
    """用假 embedding 把仓库中的 6 份工艺文件（docs/process/）入库到临时目录的 Chroma，返回 ProcessDocIndex。"""
    from idam.config import project_path
    from idam.neu.rag import ProcessDocIndex, load_chunks

    index = ProcessDocIndex(tmp_path / "chroma", embedder=fake_embedder)
    index.build(load_chunks(project_path("docs/process")))
    return index
