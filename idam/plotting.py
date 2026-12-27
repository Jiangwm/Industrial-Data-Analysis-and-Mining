"""项目通用绘图：中文字体、混淆矩阵、训练曲线、多方案训练曲线对比。函数返回 Figure，由调用方保存或显示。"""

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

_CHINESE_FONTS = ["Microsoft YaHei", "SimHei", "DengXian", "Noto Sans CJK SC"]


def use_chinese_font() -> None:
    plt.rcParams["font.sans-serif"] = _CHINESE_FONTS + plt.rcParams["font.sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False


def plot_confusion_matrix(cm: Sequence[Sequence[int]], labels: Sequence[str], title: str) -> Figure:
    use_chinese_font()
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set(
        xticks=range(len(labels)), yticks=range(len(labels)),
        xticklabels=labels, yticklabels=labels,
        xlabel="预测类别", ylabel="真实类别", title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    threshold = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > threshold else "black")
    fig.tight_layout()
    return fig


def plot_training_curves(history: pd.DataFrame, title: str) -> Figure:
    """history 需含 epoch、train_loss、val_loss、train_acc、val_acc 列。"""
    use_chinese_font()
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 4))
    ax_loss.plot(history["epoch"], history["train_loss"], label="训练")
    ax_loss.plot(history["epoch"], history["val_loss"], label="验证")
    ax_loss.set(xlabel="epoch", ylabel="交叉熵损失", title="损失")
    ax_acc.plot(history["epoch"], history["train_acc"], label="训练")
    ax_acc.plot(history["epoch"], history["val_acc"], label="验证")
    ax_acc.set(xlabel="epoch", ylabel="Accuracy", title="准确率")
    for ax in (ax_loss, ax_acc):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    return fig


class Panel(NamedTuple):
    """plot_curve_comparison 的一个子图：画 history 的哪一列、子图标题、纵轴是否取对数、纵轴范围。"""

    column: str
    title: str
    log: bool = False
    ylim: tuple[float, float] | None = None


def plot_curve_comparison(
    histories: Mapping[str, Sequence[pd.DataFrame]], panels: Sequence[Panel], title: str, ncols: int = 3
) -> Figure:
    """多个方案的训练曲线叠加对比。histories 为 {方案名: [各次运行的 history]}，history 需含 epoch 与各子图的列。

    每个方案画各次运行按 epoch 的均值，阴影为最小值~最大值；只有一次运行时只画曲线。
    """
    use_chinese_font()
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.6 * nrows), squeeze=False)
    for ax, panel in zip(axes.flat, panels):
        for color, (name, runs) in zip(plt.rcParams["axes.prop_cycle"].by_key()["color"], histories.items()):
            values = pd.concat([h.set_index("epoch")[panel.column] for h in runs], axis=1)
            ax.plot(values.index, values.mean(axis=1), color=color, label=name, lw=1.5)
            if len(runs) > 1:
                ax.fill_between(values.index, values.min(axis=1), values.max(axis=1), color=color, alpha=0.2, lw=0)
        ax.set(xlabel="epoch", title=panel.title)
        if panel.log:
            ax.set_yscale("log")
        if panel.ylim is not None:
            ax.set_ylim(*panel.ylim)
        ax.grid(alpha=0.3, which="both" if panel.log else "major")
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    return fig
