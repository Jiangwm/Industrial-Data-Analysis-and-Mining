"""质检使用的缺陷检测器：输入一张图片，返回检出的框列表（YOLO 实现见工单 #11，接口与测试桩见工单 #14）。

- Detector：检测器接口（Protocol），detect(image) → list[DetectedBox]，按置信度从高到低排列，没有检出时为空列表。
  质检服务（idam.neu.quality）只依赖这个接口。
- YoloDetector：正式实现，加载 python -m idam.neu.train_detector 生成的 YOLO 权重。
- ScriptedDetector：测试桩，按图片编号返回预先给定的框，不加载模型、不读图片。

框的缺陷类别为 idam.neu.metadata.DEFECT_CLASSES 中的 name（如 "rolled-in_scale"），坐标为原图像素坐标。

置信度阈值、NMS IoU 阈值与输入尺寸只在 configs/neu.toml 的 [detector] 中设置一处：用
YoloDetector.from_config(weights, config["detector"]) 创建检测器，与训练、评估所用的值一致。
"""

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
from PIL import Image

from idam.neu.metadata import CLASS_NAMES


@dataclass(frozen=True)
class DetectedBox:
    """一个检出的缺陷框；坐标为原图的连续像素坐标，左上角为 (0, 0)。"""

    defect_class: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return self.x1, self.y1, self.x2, self.y2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class Detector(Protocol):
    """检测器接口：一张图片（路径、PIL 图像或数组）→ 检出的框，按置信度从高到低排列；没有检出时返回空列表。"""

    def detect(self, image: Any) -> list[DetectedBox]: ...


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
    """YOLO 缺陷检测器，Detector 接口的正式实现。

    Args:
        weights: 权重文件路径（如 results/neu/det/yolo11n/weights/best.pt），或已加载的 Ultralytics YOLO 模型
            （需有 names 与 predict，测试中可传入桩）。
        conf: 置信度阈值，低于它的框不输出。
        iou: NMS 的 IoU 阈值。
        imgsz: 推理输入尺寸，与训练相同。
        device: 推理设备，如 "cpu"、0；None 时由 Ultralytics 选择（有 GPU 时用 GPU）。

    conf、iou、imgsz 没有默认值，按配置创建时用 from_config。
    """

    def __init__(self, weights: str | Path | Any, conf: float, iou: float, imgsz: int,
                 device: str | int | None = None):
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
        self._conf, self._iou, self._imgsz, self._device = conf, iou, imgsz, device
        self.last_speed: dict[str, float] | None = None  # 最近一次 detect 的预处理、推理、后处理用时（毫秒）

    @classmethod
    def from_config(cls, weights: str | Path | Any, detector_cfg: Mapping[str, Any],
                    device: str | int | None = None) -> "YoloDetector":
        """按配置的 [detector] 段（config["detector"]）中的 conf、iou、imgsz 创建检测器。"""
        return cls(weights, conf=detector_cfg["conf"], iou=detector_cfg["iou"], imgsz=detector_cfg["imgsz"],
                   device=device)

    @property
    def conf(self) -> float:
        return self._conf

    @property
    def iou(self) -> float:
        return self._iou

    @property
    def imgsz(self) -> int:
        return self._imgsz

    @property
    def device(self) -> str | int | None:
        return self._device

    def detect(self, image: Any) -> list[DetectedBox]:
        """检测一张图片，返回按置信度从高到低排列的框；没有检出时返回空列表。"""
        result = self.model.predict(_source(image), conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                                    device=self.device, verbose=False)[0]
        self.last_speed = dict(result.speed)
        boxes = result.boxes
        detected = [
            DetectedBox(CLASS_NAMES[int(c)], float(p), *map(float, xyxy))
            for xyxy, p, c in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())
        ]
        return sorted(detected, key=lambda b: -b.confidence)


def image_id_of(image: str | Path) -> str:
    """图片路径或图片编号 → 图片编号（文件名主干），如 results/x/scratches_12.jpg → "scratches_12"。"""
    if not isinstance(image, (str, Path)):
        raise TypeError(f"ScriptedDetector 只接受图片路径或图片编号，实际为 {type(image).__name__}")
    return Path(image).stem


class ScriptedDetector:
    """测试桩：按图片编号返回预先给定的框，不加载模型、不读图片。

    Args:
        boxes: 图片编号 → 该图片的框（DetectedBox）。编号不在其中的图片返回 default。
        default: 其余图片的框，默认为空（未检出）。

    detect 接受图片路径或图片编号（取文件名主干，如 scratches_12.jpg → scratches_12），返回按置信度从高到低排列的框；
    calls 依次记下每次收到的图片编号。缺陷类别不是 6 个 NEU 缺陷类别之一时，构造时报 ValueError。
    """

    def __init__(self, boxes: Mapping[str, Iterable[DetectedBox]] | None = None, default: Iterable[DetectedBox] = ()):
        self.boxes = {image_id: list(b) for image_id, b in (boxes or {}).items()}
        self.default = list(default)
        unknown = sorted({b.defect_class for b in [*self.default, *(x for v in self.boxes.values() for x in v)]}
                         - set(CLASS_NAMES))
        if unknown:
            raise ValueError(f"未知的缺陷类别 {unknown}，应为 {CLASS_NAMES} 之一")
        self.calls: list[str] = []

    def detect(self, image: str | Path) -> list[DetectedBox]:
        image_id = image_id_of(image)
        self.calls.append(image_id)
        return sorted(self.boxes.get(image_id, self.default), key=lambda b: -b.confidence)
