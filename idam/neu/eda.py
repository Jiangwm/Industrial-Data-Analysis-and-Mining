"""NEU 数据探索：样例图、类别分布、标注框尺寸分布。函数返回 DataFrame 或 Figure，供 notebook 调用。"""

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pandas as pd
from PIL import Image

from idam.neu.dataset import SUBSETS, read_voc_boxes
from idam.neu.metadata import CLASS_NAMES, CLASS_ZH, IMAGE_SIZE
from idam.plotting import use_chinese_font


def box_table(split: pd.DataFrame) -> pd.DataFrame:
    """划分表中每张图的全部标注框，每行一个框。

    列：image_id、file_class（文件名所属缺陷类别）、defect_class（框的缺陷类别）、subset、
    xmin/ymin/xmax/ymax、width、height、area、aspect_ratio（宽 / 高）。
    """
    rows = []
    for _, image in split.iterrows():
        for box in read_voc_boxes(image["det_annotation"]):
            rows.append({
                "image_id": image["image_id"], "file_class": image["defect_class"],
                "defect_class": box.defect_class, "subset": image["subset"],
                "xmin": box.xmin, "ymin": box.ymin, "xmax": box.xmax, "ymax": box.ymax,
                "width": box.width, "height": box.height,
            })
    boxes = pd.DataFrame(rows)
    boxes["area"] = boxes["width"] * boxes["height"]
    boxes["aspect_ratio"] = boxes["width"] / boxes["height"]
    return boxes


def split_counts(split: pd.DataFrame) -> pd.DataFrame:
    """各缺陷类别在 train/val/test 中的图片数。"""
    counts = split.groupby(["defect_class", "subset"]).size().unstack()[list(SUBSETS)]
    counts = counts.reindex(CLASS_NAMES)
    counts["合计"] = counts.sum(axis=1)
    counts.index = [f"{CLASS_ZH[c]}（{c}）" for c in counts.index]
    return counts


def plot_class_samples(split: pd.DataFrame, n_per_class: int = 5, seed: int = 0) -> Figure:
    """每个缺陷类别随机取 n 张 NEU-CLS 原图（灰度）。"""
    use_chinese_font()
    fig, axes = plt.subplots(len(CLASS_NAMES), n_per_class, figsize=(1.8 * n_per_class, 1.9 * len(CLASS_NAMES)))
    for row, name in enumerate(CLASS_NAMES):
        samples = split[split["defect_class"] == name].sample(n_per_class, random_state=seed)
        for col, (_, image) in enumerate(samples.iterrows()):
            ax = axes[row, col]
            ax.imshow(Image.open(image["cls_path"]), cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(image["cls_path"].name, fontsize=8)
            if col == 0:
                ax.set_ylabel(CLASS_ZH[name], fontsize=11)
    fig.suptitle("NEU-CLS 各缺陷类别样例")
    fig.tight_layout()
    return fig


def plot_class_samples_with_boxes(split: pd.DataFrame, n_per_class: int = 4, seed: int = 0) -> Figure:
    """每个缺陷类别取 n 张 NEU-DET 图，画出标注框；与文件名类别不同的框用红色标出。"""
    use_chinese_font()
    fig, axes = plt.subplots(len(CLASS_NAMES), n_per_class, figsize=(2 * n_per_class, 2.1 * len(CLASS_NAMES)))
    for row, name in enumerate(CLASS_NAMES):
        samples = split[split["defect_class"] == name].sample(n_per_class, random_state=seed)
        for col, (_, image) in enumerate(samples.iterrows()):
            ax = axes[row, col]
            ax.imshow(Image.open(image["det_image"]).convert("L"), cmap="gray", vmin=0, vmax=255)
            for box in read_voc_boxes(image["det_annotation"]):
                color = "lime" if box.defect_class == name else "red"
                ax.add_patch(plt.Rectangle((box.xmin, box.ymin), box.width, box.height, fill=False, color=color, lw=1.2))
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(image["image_id"], fontsize=7)
            if col == 0:
                ax.set_ylabel(CLASS_ZH[name], fontsize=11)
    fig.suptitle("NEU-DET 标注框样例（绿：与文件名同类；红：其他类别）")
    fig.tight_layout()
    return fig


def plot_class_distribution(split: pd.DataFrame, boxes: pd.DataFrame) -> Figure:
    """左：各类图片数按子集堆叠；右：各类标注框数与每张图的框数分布。"""
    use_chinese_font()
    zh = [CLASS_ZH[c] for c in CLASS_NAMES]
    fig, (ax_img, ax_box, ax_per) = plt.subplots(1, 3, figsize=(15, 4))

    counts = split.groupby(["defect_class", "subset"]).size().unstack().reindex(CLASS_NAMES)[list(SUBSETS)]
    bottom = None
    for subset in counts.columns:
        ax_img.bar(zh, counts[subset], bottom=bottom, label=subset)
        bottom = counts[subset] if bottom is None else bottom + counts[subset]
    ax_img.set(title="各类图片数（按子集）", ylabel="图片数")
    ax_img.legend()

    box_counts = boxes["defect_class"].value_counts().reindex(CLASS_NAMES)
    ax_box.bar(zh, box_counts, color="tab:orange")
    for x, v in enumerate(box_counts):
        ax_box.text(x, v, int(v), ha="center", va="bottom", fontsize=9)
    ax_box.set(title=f"各类标注框数（共 {len(boxes)} 个）", ylabel="框数")

    per_image = boxes.groupby("image_id").size().value_counts().sort_index()
    ax_per.bar(per_image.index, per_image.values, color="tab:green")
    ax_per.set(title="每张图的标注框数", xlabel="框数", ylabel="图片数", xticks=per_image.index)
    fig.tight_layout()
    return fig


def plot_box_sizes(boxes: pd.DataFrame) -> Figure:
    """左：框宽高散点；中：框面积占图像比例箱线图；右：宽高比（对数）箱线图。"""
    use_chinese_font()
    zh = [CLASS_ZH[c] for c in CLASS_NAMES]
    fig, (ax_wh, ax_area, ax_ratio) = plt.subplots(1, 3, figsize=(15, 4.5))
    for name in CLASS_NAMES:
        b = boxes[boxes["defect_class"] == name]
        ax_wh.scatter(b["width"], b["height"], s=6, alpha=0.5, label=CLASS_ZH[name])
    ax_wh.set(title="标注框宽高（像素）", xlabel="宽", ylabel="高", xlim=(0, 205), ylim=(0, 205))
    ax_wh.legend(markerscale=2, fontsize=8)

    groups = [boxes.loc[boxes["defect_class"] == c, "area"] / IMAGE_SIZE**2 for c in CLASS_NAMES]
    ax_area.boxplot(groups, tick_labels=zh)
    ax_area.set(title="框面积 / 图像面积", ylabel="比例")

    ratios = [boxes.loc[boxes["defect_class"] == c, "aspect_ratio"] for c in CLASS_NAMES]
    ax_ratio.boxplot(ratios, tick_labels=zh)
    ax_ratio.set_yscale("log")
    ax_ratio.set(title="宽高比（宽 / 高，对数坐标）", ylabel="宽高比")
    fig.tight_layout()
    return fig


def box_size_summary(boxes: pd.DataFrame) -> pd.DataFrame:
    """各类标注框数量、含该类框的图平均框数、宽/高/面积占比/宽高比的中位数。"""
    g = boxes.groupby("defect_class")
    summary = pd.DataFrame({
        "框数": g.size(),
        "含该类的图平均框数": g.size() / g["image_id"].nunique(),
        "宽中位数": g["width"].median(),
        "高中位数": g["height"].median(),
        "面积占比中位数": g["area"].median() / IMAGE_SIZE**2,
        "宽高比中位数": g["aspect_ratio"].median(),
    }).reindex(CLASS_NAMES)
    summary.index = [CLASS_ZH[c] for c in summary.index]
    return summary.round(3)


def cross_class_boxes(boxes: pd.DataFrame) -> pd.DataFrame:
    """框类别与文件名类别不同的框数（行：文件名类别，列：框类别）。"""
    other = boxes[boxes["defect_class"] != boxes["file_class"]]
    table = pd.crosstab(other["file_class"], other["defect_class"])
    table.index = [CLASS_ZH[c] for c in table.index]
    table.columns = [CLASS_ZH[c] for c in table.columns]
    return table
