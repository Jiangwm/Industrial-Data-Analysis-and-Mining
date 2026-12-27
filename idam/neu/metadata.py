"""NEU 缺陷类别常量表，以 docs/NEU/README.md 的命名对照表为准。

类别 ID 即在 DEFECT_CLASSES 中的位置，分类与检测共用。
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class DefectClass:
    name: str  # NEU-DET 文件前缀与 XML <name>，如 "rolled-in_scale"
    cls_prefix: str  # NEU-CLS 文件前缀，如 "RS"
    zh: str  # 中文名（GLOSSARY.md）


DEFECT_CLASSES: tuple[DefectClass, ...] = (
    DefectClass("crazing", "Cr", "龟裂"),
    DefectClass("inclusion", "In", "夹杂"),
    DefectClass("patches", "Pa", "斑块"),
    DefectClass("pitted_surface", "PS", "麻点"),
    DefectClass("rolled-in_scale", "RS", "轧入氧化皮"),
    DefectClass("scratches", "Sc", "划痕"),
)
CLASS_NAMES: tuple[str, ...] = tuple(d.name for d in DEFECT_CLASSES)
CLASS_ID: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}  # 类别名 → 类别 ID（YOLO 标签、混淆矩阵下标）
CLASS_ZH: dict[str, str] = {d.name: d.zh for d in DEFECT_CLASSES}
BY_CLS_PREFIX: dict[str, DefectClass] = {d.cls_prefix: d for d in DEFECT_CLASSES}

IMAGE_SIZE = 200  # 原图边长，像素
