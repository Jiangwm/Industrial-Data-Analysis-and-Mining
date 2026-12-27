"""质检智能体使用的缺陷检测器：加载训练好的 YOLO 权重，输入一张图片，返回检出的框列表（工单 #11）。

后续工单会定义抽象的检测器接口，这里只提供 YOLO 实现。框的缺陷类别为 idam.neu.metadata.DEFECT_CLASSES 中的
name（如 "rolled-in_scale"），坐标为原图像素坐标。权重由 python -m idam.neu.train_detector 生成。
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from idam.neu.metadata import CLASS_NAMES

DEFAULT_CONF = 0.25  # 与 Ultralytics predict 的默认值相同
DEFAULT_IOU = 0.5  # NMS 的 IoU 阈值，与 Ultralytics 8.4 predict 的默认值相同
DEFAULT_IMGSZ = 416


@dataclass(frozen=True)
class DetectedBox:
    """一个检出的缺陷框；坐标为原图的连续像素坐标，左上角为 (0, 0)。"""

    defect_class: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _source(image: Any) -> Any:
    """图片路径、PIL 图像或 numpy 数组 → Ultralytics 可接受的输入。

    灰度图复制为 3 通道；3 通道 numpy 数组按 OpenCV 的 BGR 顺序理解（NEU 图三个通道相同，顺序不影响结果）。
    """
    if isinstance(image, (str, Path)):
        return str(image)
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    array = np.asarray(image)
    if array.ndim == 2:
        return np.ascontiguousarray(np.repeat(array[:, :, None], 3, axis=2))
    if array.ndim == 3 and array.shape[2] == 1:
        return np.ascontiguousarray(np.repeat(array, 3, axis=2))
    return array


class YoloDetector:
    """YOLO 缺陷检测器。

    Args:
        weights: 权重文件路径（如 results/neu/det/yolo11n/weights/best.pt），或已加载的 Ultralytics YOLO 模型
            （需有 names 与 predict，测试中可传入桩）。
        conf: 置信度阈值，低于它的框不输出。
        iou: NMS 的 IoU 阈值。
        imgsz: 推理输入尺寸，与训练相同。
        device: 推理设备，如 "cpu"、0；None 时由 Ultralytics 选择（有 GPU 时用 GPU）。
    """

    def __init__(self, weights: str | Path | Any, conf: float = DEFAULT_CONF, iou: float = DEFAULT_IOU,
                 imgsz: int = DEFAULT_IMGSZ, device: str | int | None = None):
        if isinstance(weights, (str, Path)):
            path = Path(weights)
            if not path.is_file():
                raise FileNotFoundError(f"找不到检测器权重 {path}，请先运行 python -m idam.neu.train_detector")
            from ultralytics import YOLO

            model = YOLO(str(path))
        else:
            model = weights
        names = tuple(model.names[i] for i in range(len(model.names)))
        if names != CLASS_NAMES:
            raise ValueError(f"检测器的类别 {names} 与 NEU 缺陷类别 {CLASS_NAMES} 不一致")
        self.model = model
        self.predict_args: dict[str, Any] = {"conf": conf, "iou": iou, "imgsz": imgsz, "device": device, "verbose": False}
        self.last_speed: dict[str, float] | None = None  # 最近一次 detect 的预处理、推理、后处理用时（毫秒）

    def detect(self, image: Any) -> list[DetectedBox]:
        """检测一张图片，返回按置信度从高到低排列的框；没有检出时返回空列表。"""
        result = self.model.predict(_source(image), **self.predict_args)[0]
        self.last_speed = dict(result.speed)
        boxes = result.boxes
        detected = [
            DetectedBox(CLASS_NAMES[int(c)], float(p), *map(float, xyxy))
            for xyxy, p, c in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())
        ]
        return sorted(detected, key=lambda b: -b.confidence)
