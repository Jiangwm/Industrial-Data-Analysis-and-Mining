"""NEU 数据集接口：扫描 NEU-CLS / NEU-DET，解析 VOC 标注，生成 CLS 与 DET 共用的划分表。

两个数据集是同一批 1,800 张图，用“缺陷类别 + 编号”对应，如 NEU-CLS 的 `Cr_1.bmp`
与 NEU-DET 的 `crazing_1.jpg`。划分表中每行一个图片编号（image_id，形如 `crazing_1`），
同时给出两个数据集的文件路径，因此同一张图在 CLS 与 DET 中必然落入同一子集。
"""

from dataclasses import dataclass
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from idam.neu.metadata import BY_CLS_PREFIX, CLASS_NAMES

SUBSETS = ("train", "val", "test")
SPLIT_RATIOS = (0.70, 0.15, 0.15)
SPLIT_SEED = 42

_STEM = re.compile(r"^(?P<prefix>.+)_(?P<number>\d+)$")


def parse_stem(path: Path) -> tuple[str, int]:
    """文件名主干 <类别前缀>_<编号> → (类别前缀, 编号)，如 rolled-in_scale_12.jpg → ("rolled-in_scale", 12)。

    前缀为 NEU-DET 的类别名或 NEU-CLS 的缩写，本函数不检查前缀是否已知；格式不符时报 ValueError。
    """
    m = _STEM.match(path.stem)
    if not m:
        raise ValueError(f"文件名不符合 <类别>_<编号> 格式：{path.name}")
    return m["prefix"], int(m["number"])


def _sort(table: pd.DataFrame) -> pd.DataFrame:
    order = {name: i for i, name in enumerate(CLASS_NAMES)}
    return (
        table.assign(_order=table["defect_class"].map(order))
        .sort_values(["_order", "number"])
        .drop(columns="_order")
        .reset_index(drop=True)
    )


def scan_cls(cls_dir: str | Path) -> pd.DataFrame:
    """扫描 NEU-CLS，只取 .bmp（忽略 Thumbs.db 等非图像文件）。

    Returns:
        列 image_id、defect_class、number、cls_path，按类别 ID 和编号排序。
    """
    rows = []
    for path in Path(cls_dir).glob("*.bmp"):
        prefix, number = parse_stem(path)
        if prefix not in BY_CLS_PREFIX:
            raise ValueError(f"未知的 NEU-CLS 类别前缀 {prefix!r}：{path.name}")
        name = BY_CLS_PREFIX[prefix].name
        rows.append({"image_id": f"{name}_{number}", "defect_class": name, "number": number, "cls_path": path})
    if not rows:
        raise FileNotFoundError(f"NEU-CLS 目录中没有 .bmp 图片：{cls_dir}")
    return _sort(pd.DataFrame(rows))


def scan_det(det_dir: str | Path) -> pd.DataFrame:
    """扫描 NEU-DET 的 IMAGES/*.jpg 与 ANNOTATIONS/*.xml，两者须一一对应。

    Returns:
        列 image_id、defect_class、number、det_image、det_annotation。
    """
    det_dir = Path(det_dir)
    images = {p.stem: p for p in (det_dir / "IMAGES").glob("*.jpg")}
    annotations = {p.stem: p for p in (det_dir / "ANNOTATIONS").glob("*.xml")}
    if not images:
        raise FileNotFoundError(f"NEU-DET 目录中没有 .jpg 图片：{det_dir / 'IMAGES'}")
    if images.keys() != annotations.keys():
        no_xml = sorted(images.keys() - annotations.keys())
        no_jpg = sorted(annotations.keys() - images.keys())
        raise ValueError(f"NEU-DET 图片与标注不一一对应：缺少标注 {no_xml[:5]}，缺少图片 {no_jpg[:5]}")
    rows = []
    for stem, image in images.items():
        prefix, number = parse_stem(image)
        if prefix not in CLASS_NAMES:
            raise ValueError(f"未知的 NEU-DET 类别前缀 {prefix!r}：{image.name}")
        rows.append({
            "image_id": stem, "defect_class": prefix, "number": number,
            "det_image": image, "det_annotation": annotations[stem],
        })
    return _sort(pd.DataFrame(rows))


def build_split_table(
    cls_dir: str | Path,
    det_dir: str | Path,
    ratios: tuple[float, float, float] = SPLIT_RATIOS,
    seed: int = SPLIT_SEED,
) -> pd.DataFrame:
    """生成 CLS 与 DET 共用的分层划分表，每个缺陷类别内按 ratios 划为 train/val/test。

    每类 n 张图中，训练取 round(0.7n)、验证取 round(0.15n)，其余为测试；每类 300 张即 210/45/45。

    Returns:
        列 image_id、defect_class、number、cls_path、det_image、det_annotation、subset。
    """
    cls = scan_cls(cls_dir)
    det = scan_det(det_dir)
    only_cls = sorted(set(cls["image_id"]) - set(det["image_id"]))
    only_det = sorted(set(det["image_id"]) - set(cls["image_id"]))
    if only_cls or only_det:
        raise ValueError(
            f"NEU-CLS 与 NEU-DET 的图片编号不一致：仅 CLS 有 {only_cls[:5]}，仅 DET 有 {only_det[:5]}"
        )
    table = cls.merge(det[["image_id", "det_image", "det_annotation"]], on="image_id")

    rng = np.random.default_rng(seed)
    subset = pd.Series("", index=table.index)
    for _, group in table.groupby("defect_class", sort=False):
        n = len(group)
        n_train, n_val = round(ratios[0] * n), round(ratios[1] * n)
        order = group.index[rng.permutation(n)]
        subset[order[:n_train]] = "train"
        subset[order[n_train : n_train + n_val]] = "val"
        subset[order[n_train + n_val :]] = "test"
    return table.assign(subset=subset)


@dataclass(frozen=True)
class Box:
    """VOC 标注框，1 起始的像素坐标。"""

    defect_class: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin


def read_voc_boxes(xml_path: str | Path) -> list[Box]:
    """读取 VOC 标注中的全部框。框类别以每个 <object><name> 为准，不用文件名推断。"""
    root = ET.parse(xml_path).getroot()
    boxes = []
    for obj in root.iter("object"):
        bndbox = obj.find("bndbox")
        coords = (float(bndbox.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        boxes.append(Box(obj.findtext("name").strip(), *coords))
    return boxes


def read_voc_size(xml_path: str | Path) -> tuple[int, int] | None:
    """VOC 标注 <size> 中的 (宽, 高)；没有 <size>、缺少宽或高、或宽高不为正时返回 None。"""
    size = ET.parse(xml_path).getroot().find("size")
    if size is None:
        return None
    try:
        width, height = (int(float(size.findtext(k))) for k in ("width", "height"))
    except (TypeError, ValueError):
        return None
    return (width, height) if width > 0 and height > 0 else None
