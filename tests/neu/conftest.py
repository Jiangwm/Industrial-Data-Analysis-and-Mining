"""质检服务测试用的桩检测器与手工产线。不加载模型、不读图片，数据库默认为内存 SQLite。

conftest 不能被测试模块直接 import（tests 下没有 __init__.py），所以桩与辅助函数通过 fixture 提供：
box、piece、scripted_detector、truth_detector 与 plant。
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from idam.neu.detector import DetectedBox
from idam.neu.metadata import CLASS_NAMES
from idam.neu.quality import BatchResult, Piece, QualityService, QualitySettings

START = datetime(2026, 12, 28, 8, 0, 0)


def make_box(defect_class: str, confidence: float = 0.9, x1: float = 10.0, y1: float = 20.0, x2: float = 60.0,
             y2: float = 120.0) -> DetectedBox:
    return DetectedBox(defect_class, confidence, x1, y1, x2, y2)


def make_piece(n: int, machine_id: int = 1, machine_seq: int | None = None, minutes: float | None = None) -> Piece:
    """全线第 n 件：图片编号 img_<n>，时间戳为 START + minutes 分钟（默认 n 分钟），machine_seq 默认为 n。"""
    return Piece(n, machine_id, n if machine_seq is None else machine_seq,
                 START + timedelta(minutes=n if minutes is None else minutes), f"img_{n}", Path(f"img_{n}.jpg"))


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
    """手工构造的产线：第 n 件（全线件号 n）的时间戳为 START + n 分钟，图片编号为 img_<n>。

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
        return (START + timedelta(minutes=n)).isoformat(sep=" ", timespec="seconds")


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
