"""分类评估指标，轴承与 NEU 分类模型共用同一输出格式。"""

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support


def classification_metrics(y_true: Sequence[int], y_pred: Sequence[int], class_names: Sequence[str]) -> dict:
    """返回 Accuracy、Macro-F1、混淆矩阵（行为真实类别、列为预测类别）与各类 precision/recall/F1。"""
    labels = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "n_samples": int(len(y_true)),
        "class_names": list(class_names),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(class_names)
        },
    }


def confusion_between(metrics: dict, a: str, b: str) -> dict[str, int]:
    """两个类别之间的误判数，如龟裂被判成轧入氧化皮的张数。"""
    names = metrics["class_names"]
    cm = np.asarray(metrics["confusion_matrix"])
    i, j = names.index(a), names.index(b)
    return {f"{a}->{b}": int(cm[i, j]), f"{b}->{a}": int(cm[j, i])}
