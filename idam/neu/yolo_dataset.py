"""NEU-DET 的 Pascal VOC 标注转换为 YOLO 格式，按共用划分表生成 Ultralytics 数据集（工单 #11）。

坐标换算：VOC 的 xmin、ymin、xmax、ymax 是 1 起始、含两端的像素序号（NEU-DET 中最小为 1、最大为 200），
第 i 个像素占连续坐标 [i − 1, i]，所以框在连续坐标中为 [xmin − 1, xmax] × [ymin − 1, ymax]。
先裁剪到图像范围 [0, W] × [0, H]，再换算为 YOLO 的归一化中心与宽高：
    cx = (x0 + x1) / 2W，cy = (y0 + y1) / 2H，w = (x1 − x0) / W，h = (y1 − y0) / H，都在 [0, 1] 内。
W、H 取 XML 的 <size>；没有 <size>（或宽高不为正）时取图片的实际尺寸。

图片按标注文件名找（划分表的 det_image 即 IMAGES/<标注文件名主干>.jpg），不用 XML 的 <filename> 或 <folder>；
每个框的类别取它自己的 <object><name>，不用文件名推断；类别和坐标完全相同的重复框只保留一个。

目录布局（Ultralytics 把图片路径中的 images 换成 labels 找标签）：
    <out_dir>/images/{train,val,test}/<图片编号>.jpg   从 NEU-DET/IMAGES 复制
    <out_dir>/labels/{train,val,test}/<图片编号>.txt   每个框一行 "<类别 ID> cx cy w h"
    <out_dir>/data.yaml                                 path 为 out_dir 的绝对路径，names 为 6 个缺陷类别
"""

from pathlib import Path
import shutil

import pandas as pd
from PIL import Image
import yaml

from idam.config import project_path
from idam.neu.dataset import SUBSETS, Box, read_voc_boxes, read_voc_size
from idam.neu.metadata import CLASS_NAMES

CLASS_ID: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}
DATA_YAML = "data.yaml"
_GENERATED = ("images", "labels")  # 重新生成前整个删除的子目录


def voc_box_edges(box: Box, width: float, height: float) -> tuple[float, float, float, float]:
    """VOC 框 → 裁剪到图像范围内的连续像素坐标 (x0, y0, x1, y1)，左上角为 (0, 0)。

    裁剪后宽或高不为正（框完全在图像外）时报 ValueError。
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"图像尺寸须为正：{width} × {height}")
    x0, x1 = (min(max(v, 0.0), width) for v in (box.xmin - 1, box.xmax))
    y0, y1 = (min(max(v, 0.0), height) for v in (box.ymin - 1, box.ymax))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"标注框裁剪到 {width:g} × {height:g} 的图像范围后宽或高不为正：{box}")
    return x0, y0, x1, y1


def voc_box_to_yolo(box: Box, width: float, height: float) -> tuple[float, float, float, float]:
    """VOC 框 → YOLO 归一化 (cx, cy, w, h)，都在 [0, 1] 内。"""
    x0, y0, x1, y1 = voc_box_edges(box, width, height)
    return (x0 + x1) / 2 / width, (y0 + y1) / 2 / height, (x1 - x0) / width, (y1 - y0) / height


def image_size(xml_path: str | Path, image_path: str | Path) -> tuple[int, int]:
    """换算用的 (宽, 高)：优先取 XML 的 <size>，没有时读图片的实际尺寸。"""
    size = read_voc_size(xml_path)
    if size is not None:
        return size
    with Image.open(image_path) as image:
        return image.size


def distinct_boxes(xml_path: str | Path) -> list[Box]:
    """标注中的全部框，去掉类别和坐标都完全相同的重复框（NEU-DET 中有 3 个），保留原顺序。

    Ultralytics 读标签时也会删除重复行；这里先去掉，让标签文件、框数统计与部署阈值统计都与训练时一致。
    """
    return list(dict.fromkeys(read_voc_boxes(xml_path)))


def yolo_labels(xml_path: str | Path, image_path: str | Path) -> list[str]:
    """一个 VOC 标注 → YOLO 标签文件的各行，每个（不重复的）<object> 一行，类别 ID 为 CLASS_NAMES 中的位置。"""
    width, height = image_size(xml_path, image_path)
    lines = []
    for box in distinct_boxes(xml_path):
        if box.defect_class not in CLASS_ID:
            raise ValueError(f"{Path(xml_path).name}：未知的缺陷类别 {box.defect_class!r}")
        try:
            cx, cy, w, h = voc_box_to_yolo(box, width, height)
        except ValueError as e:
            raise ValueError(f"{Path(xml_path).name}：{e}") from None
        lines.append(f"{CLASS_ID[box.defect_class]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def write_data_yaml(out_dir: Path) -> Path:
    data = {
        "path": out_dir.resolve().as_posix(),
        **{subset: f"images/{subset}" for subset in SUBSETS},
        "nc": len(CLASS_NAMES),
        "names": dict(enumerate(CLASS_NAMES)),
    }
    path = out_dir / DATA_YAML
    header = "# 由 python -m idam.neu.export_yolo 按共用划分表（split.csv）生成，请勿手工修改\n"
    path.write_text(header + yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def export_yolo(split: pd.DataFrame, out_dir: str | Path) -> Path:
    """按划分表把每张 NEU-DET 图复制到 images/<子集>/，标签写到 labels/<子集>/，并生成 data.yaml。

    split 为 build_split_table 的输出（或读入的 split.csv，相对路径按项目根目录解析）。重新生成前先删除
    out_dir 下原有的 images/、labels/（含 Ultralytics 的 labels/*.cache）和 data.yaml，所以结果只取决于本次的划分表。

    Returns:
        data.yaml 的路径。
    """
    out_dir = Path(out_dir)
    for sub in _GENERATED:
        if (out_dir / sub).exists():
            shutil.rmtree(out_dir / sub)
    (out_dir / DATA_YAML).unlink(missing_ok=True)
    for sub in _GENERATED:
        for subset in SUBSETS:
            (out_dir / sub / subset).mkdir(parents=True)

    for _, row in split.iterrows():
        if row["subset"] not in SUBSETS:
            raise ValueError(f"{row['image_id']}：未知的子集 {row['subset']!r}")
        image, annotation = project_path(row["det_image"]), project_path(row["det_annotation"])
        if image.stem != annotation.stem:
            raise ValueError(f"图片与标注的文件名不对应：{image.name}、{annotation.name}")
        lines = yolo_labels(annotation, image)
        shutil.copyfile(image, out_dir / "images" / row["subset"] / f"{row['image_id']}{image.suffix}")
        label = out_dir / "labels" / row["subset"] / f"{row['image_id']}.txt"
        label.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return write_data_yaml(out_dir)


def yolo_counts(out_dir: str | Path) -> pd.DataFrame:
    """由生成的文件统计各缺陷类别在各子集中的图片数与框数。

    图片按文件名所属的缺陷类别计（images_<子集>），框按标签中的类别 ID 计（boxes_<子集>）。
    行为 CLASS_NAMES，另加“合计”行。
    """
    out_dir = Path(out_dir)
    counts = pd.DataFrame(0, index=list(CLASS_NAMES), columns=[f"{k}_{s}" for k in ("images", "boxes") for s in SUBSETS])
    for subset in SUBSETS:
        for image in (out_dir / "images" / subset).iterdir():
            counts.loc[image.stem.rsplit("_", 1)[0], f"images_{subset}"] += 1
        for label in (out_dir / "labels" / subset).glob("*.txt"):
            for line in label.read_text(encoding="utf-8").splitlines():
                counts.loc[CLASS_NAMES[int(line.split()[0])], f"boxes_{subset}"] += 1
    counts.loc["合计"] = counts.sum()
    return counts
