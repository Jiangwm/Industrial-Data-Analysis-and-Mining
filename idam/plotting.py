"""项目通用绘图：中文字体、混淆矩阵、训练曲线。函数返回 Figure，由调用方保存或显示。"""

from collections.abc import Sequence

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
