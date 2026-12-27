"""质检服务测试用的手工产线：按顺序给出每件的机台与检出框，桩检测器返回这些框，数据库默认为内存 SQLite。"""

from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from idam.neu.detector import DetectedBox, ScriptedDetector
from idam.neu.quality import BatchResult, Piece, QualityService

START = datetime(2026, 12, 28, 8, 0, 0)


def make_box(defect_class: str, confidence: float = 0.9, x1: float = 10.0, y1: float = 20.0, x2: float = 60.0,
             y2: float = 120.0) -> DetectedBox:
    return DetectedBox(defect_class, confidence, x1, y1, x2, y2)


class Plant:
    """手工构造的产线：第 n 件（全线件号 n）的时间戳为 START + n 分钟，图片编号为 img_<n>。

    produce((机台, 检出), ...) 依次加入各件并作为一批处理。检出可以是缺陷类别名（一个置信度 0.9 的框）、
    None（未检出缺陷）或 DetectedBox 列表。
    """

    def __init__(self, db=":memory:", **service_kwargs):
        self.detector = ScriptedDetector()
        self.service = QualityService(self.detector, db, **service_kwargs)
        self.queries = self.service.queries
        self.n = 0
        self.seq: dict[int, int] = defaultdict(int)

    def piece(self, machine_id: int, detected=None) -> Piece:
        self.n += 1
        self.seq[machine_id] += 1
        image_id = f"img_{self.n}"
        if isinstance(detected, str):
            detected = [make_box(detected)]
        self.detector.boxes[image_id] = list(detected or [])
        return Piece(self.n, machine_id, self.seq[machine_id], START + timedelta(minutes=self.n), image_id,
                     Path(f"{image_id}.jpg"))

    def produce(self, *specs) -> BatchResult:
        return self.service.process_pieces([self.piece(machine_id, detected) for machine_id, detected in specs])

    def time(self, n: int) -> str:
        """第 n 件的时间戳字符串（与查询输出的格式相同）。"""
        return (START + timedelta(minutes=n)).isoformat(sep=" ", timespec="seconds")


@pytest.fixture
def plant():
    """Plant 的工厂：plant(**QualityService 参数)；测试结束时关闭服务。"""
    plants = []

    def make(**kwargs) -> Plant:
        plants.append(Plant(**kwargs))
        return plants[-1]

    yield make
    for p in plants:
        p.service.close()
