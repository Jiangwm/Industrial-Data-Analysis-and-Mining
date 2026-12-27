"""按部署阈值统计检测结果：把检测器输出的框与标注框匹配，得到带“背景”的混淆矩阵（工单 #11）。

mAP 由 Ultralytics 在 conf = 0.001 下计算，衡量的是整条 PR 曲线；质检智能体实际只用置信度不低于部署阈值
（默认 0.25）的框。这里用这些框统计每个缺陷类别有多少标注框被正确检出、检成了别的类别、漏检，以及多少框是误检。

匹配规则与 Ultralytics 的 ConfusionMatrix 相同：不区分类别，按置信度从高到低，每个检出框认领尚未被认领、
IoU 最大且大于阈值（默认 0.5，与 mAP@0.5 一致）的标注框。
"""

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from idam.neu.detector import DetectedBox
from idam.neu.metadata import CLASS_NAMES, CLASS_ZH
from idam.neu.yolo_dataset import CLASS_ID, distinct_boxes, image_size, voc_box_edges

BACKGROUND = len(CLASS_NAMES)  # 混淆矩阵最后一行 / 列：背景（行：误检，列：漏检）


class TruthBox(NamedTuple):
    """标注框，连续像素坐标（与 DetectedBox 相同）。"""

    defect_class: str
    x1: float
    y1: float
    x2: float
    y2: float


def truth_boxes(xml_path: str | Path, image_path: str | Path) -> list[TruthBox]:
    """VOC 标注 → 标注框，坐标换算与去重都与 YOLO 标签相同（见 idam.neu.yolo_dataset）。"""
    width, height = image_size(xml_path, image_path)
    return [TruthBox(b.defect_class, *voc_box_edges(b, width, height)) for b in distinct_boxes(xml_path)]


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """两个 (x1, y1, x2, y2) 框的 IoU。"""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_detections(truth: Sequence[TruthBox], detections: Sequence[DetectedBox], iou_thres: float = 0.5) -> np.ndarray:
    """一张图的混淆矩阵，形状 (7, 7)：行为真实类别，列为检出类别，下标 6 为背景。

    m[t, p]：类别 t 的标注框被检为类别 p；m[t, 6]：类别 t 的标注框漏检；m[6, p]：类别 p 的检出框没有对应的标注框（误检）。
    """
    matrix = np.zeros((BACKGROUND + 1, BACKGROUND + 1), dtype=int)
    claimed: set[int] = set()
    for det in sorted(detections, key=lambda d: -d.confidence):
        det_xyxy = (det.x1, det.y1, det.x2, det.y2)
        best, best_iou = None, iou_thres
        for i, t in enumerate(truth):
            if i in claimed:
                continue
            iou = box_iou(t[1:], det_xyxy)
            if iou > best_iou:
                best, best_iou = i, iou
        if best is None:
            matrix[BACKGROUND, CLASS_ID[det.defect_class]] += 1
        else:
            claimed.add(best)
            matrix[CLASS_ID[truth[best].defect_class], CLASS_ID[det.defect_class]] += 1
    for i, t in enumerate(truth):
        if i not in claimed:
            matrix[CLASS_ID[t.defect_class], BACKGROUND] += 1
    return matrix


def deployment_summary(matrix: np.ndarray) -> pd.DataFrame:
    """由混淆矩阵得到各缺陷类别的标注框数、正确检出、检错类别、漏检、误检，以及按框计的检出率与精确率。

    检出率 = 正确检出 / 标注框数；精确率 = 正确检出 / 检为该类的框数（含检错类别和误检）；分母为 0 时为 NaN。
    """
    rows = []
    for c, name in enumerate(CLASS_NAMES):
        n_truth = int(matrix[c].sum())
        correct = int(matrix[c, c])
        predicted = int(matrix[:, c].sum())
        rows.append({
            "defect_class": name, "zh": CLASS_ZH[name], "n_boxes": n_truth, "correct": correct,
            "wrong_class": n_truth - correct - int(matrix[c, BACKGROUND]), "missed": int(matrix[c, BACKGROUND]),
            "false_positive": int(matrix[BACKGROUND, c]), "n_detected": predicted,
            "recall": correct / n_truth if n_truth else np.nan,
            "precision": correct / predicted if predicted else np.nan,
        })
    return pd.DataFrame(rows)
