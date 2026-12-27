"""S3 质检部分的检测器：YOLO 检测器包装、部署阈值下的检出统计、YOLO11n 的训练参数。

不加载真实权重、不用 GPU：检测器换成返回固定结果的桩模型。
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image
import pytest

from idam.config import load_config, project_path
from idam.neu.det_eval import BACKGROUND, TruthBox, deployment_summary, match_detections
from idam.neu.detector import DetectedBox, YoloDetector
from idam.neu.metadata import CLASS_NAMES
from idam.neu.train_detector import pretrained_path, run_dir, train_args


class FakeYolo:
    """模仿 Ultralytics YOLO 的 names 与 predict：每次返回同一组框，并记下收到的输入与参数。"""

    def __init__(self, boxes, names=None):
        self.names = dict(enumerate(CLASS_NAMES if names is None else names))
        self.boxes = boxes  # [(cls, conf, x1, y1, x2, y2)]
        self.calls = []

    def predict(self, source, **kwargs):
        self.calls.append((source, kwargs))
        b = np.array(self.boxes, dtype=float).reshape(-1, 6)
        result = SimpleNamespace(
            boxes=SimpleNamespace(cls=b[:, 0], conf=b[:, 1], xyxy=b[:, 2:]),
            speed={"preprocess": 0.1, "inference": 1.0, "postprocess": 0.2},
        )
        return [result]


def test_detect_returns_defect_class_names_confidence_and_pixel_boxes_sorted_by_confidence():
    model = FakeYolo([(5, 0.4, 10, 20, 30, 180), (4, 0.9, 0.5, 1.5, 100, 120)])
    detector = YoloDetector(model, conf=0.3, iou=0.6, imgsz=416, device="cpu")

    boxes = detector.detect(np.zeros((200, 200, 3), dtype=np.uint8))

    assert boxes == [
        DetectedBox("rolled-in_scale", 0.9, 0.5, 1.5, 100.0, 120.0),
        DetectedBox("scratches", 0.4, 10.0, 20.0, 30.0, 180.0),
    ]
    assert model.calls[0][1] == {"conf": 0.3, "iou": 0.6, "imgsz": 416, "device": "cpu", "verbose": False}
    assert detector.last_speed == {"preprocess": 0.1, "inference": 1.0, "postprocess": 0.2}
    assert boxes[0].to_dict() == {"defect_class": "rolled-in_scale", "confidence": 0.9,
                                  "x1": 0.5, "y1": 1.5, "x2": 100.0, "y2": 120.0}


def test_detect_returns_empty_list_without_detections():
    assert YoloDetector(FakeYolo([])).detect(np.zeros((200, 200, 3), dtype=np.uint8)) == []


def test_grayscale_inputs_are_given_three_channels(tmp_path):
    model = FakeYolo([])
    detector = YoloDetector(model)
    gray = np.full((200, 200), 7, dtype=np.uint8)

    detector.detect(gray)
    detector.detect(Image.fromarray(gray))
    detector.detect(tmp_path / "x.jpg")

    array, pil, path = (source for source, _ in model.calls)
    assert array.shape == (200, 200, 3) and (array == 7).all()
    assert pil.mode == "RGB"
    assert path == str(tmp_path / "x.jpg")


def test_model_with_other_class_names_is_rejected():
    with pytest.raises(ValueError, match="类别"):
        YoloDetector(FakeYolo([], names=[f"c{i}" for i in range(6)]))


def test_missing_weights_file_is_reported_without_downloading(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_detector"):
        YoloDetector(tmp_path / "weights" / "best.pt")


# ---------- 部署阈值下的检出统计 ----------

def det(name, conf, x1, y1, x2, y2):
    return DetectedBox(name, conf, x1, y1, x2, y2)


def test_matching_counts_correct_wrong_class_missed_and_false_positive_boxes():
    truth = [
        TruthBox("patches", 0, 0, 100, 100),      # 检对
        TruthBox("crazing", 100, 100, 200, 200),  # 检成轧入氧化皮
        TruthBox("scratches", 0, 150, 20, 200),   # 漏检
    ]
    detections = [
        det("patches", 0.9, 0, 0, 100, 90),       # IoU 0.9
        det("rolled-in_scale", 0.8, 100, 100, 200, 200),
        det("inclusion", 0.7, 150, 0, 200, 50),   # 没有对应的标注框
    ]

    m = match_detections(truth, detections, iou_thres=0.5)

    c = {name: i for i, name in enumerate(CLASS_NAMES)}
    assert m[c["patches"], c["patches"]] == 1
    assert m[c["crazing"], c["rolled-in_scale"]] == 1
    assert m[c["scratches"], BACKGROUND] == 1
    assert m[BACKGROUND, c["inclusion"]] == 1
    assert m.sum() == 4


def test_each_truth_box_is_claimed_once_by_the_most_confident_detection():
    truth = [TruthBox("inclusion", 0, 0, 50, 100)]
    detections = [det("scratches", 0.3, 0, 0, 50, 100), det("inclusion", 0.6, 0, 5, 50, 100)]

    m = match_detections(truth, detections)

    i, s = CLASS_NAMES.index("inclusion"), CLASS_NAMES.index("scratches")
    assert m[i, i] == 1  # 置信度高的检出框先认领
    assert m[BACKGROUND, s] == 1  # 重复的框算误检
    assert m[i, BACKGROUND] == 0


def test_detection_below_the_iou_threshold_does_not_match():
    truth = [TruthBox("patches", 0, 0, 100, 100)]

    m = match_detections(truth, [det("patches", 0.9, 50, 0, 150, 100)], iou_thres=0.5)  # IoU = 1/3

    p = CLASS_NAMES.index("patches")
    assert m[p, BACKGROUND] == 1 and m[BACKGROUND, p] == 1 and m[p, p] == 0


def test_deployment_summary_rates_per_defect_class():
    m = np.zeros((7, 7), dtype=int)
    m[0, 0], m[0, 4], m[0, BACKGROUND] = 6, 1, 3   # 龟裂 10 个标注框：检对 6、检成轧入氧化皮 1、漏检 3
    m[4, 4], m[BACKGROUND, 4] = 2, 1               # 轧入氧化皮 2 个都检对，另有 1 个误检

    summary = deployment_summary(m).set_index("defect_class")

    crazing, scale = summary.loc["crazing"], summary.loc["rolled-in_scale"]
    assert (crazing["n_boxes"], crazing["correct"], crazing["wrong_class"], crazing["missed"]) == (10, 6, 1, 3)
    assert crazing["recall"] == pytest.approx(0.6) and crazing["precision"] == pytest.approx(1.0)
    assert (scale["n_detected"], scale["false_positive"]) == (4, 1)
    assert scale["recall"] == pytest.approx(1.0) and scale["precision"] == pytest.approx(0.5)
    assert summary.loc["patches", "n_boxes"] == 0 and pd.isna(summary.loc["patches", "recall"])


# ---------- 训练参数 ----------

def test_project_config_trains_at_416_and_closes_mosaic_for_the_last_10_epochs(tmp_path):
    config = load_config("configs/neu.toml")
    cfg = config["detector"]
    out_dir = run_dir(config)

    args = train_args(cfg, tmp_path / "data.yaml", out_dir, "0")

    assert args["imgsz"] == 416 and args["close_mosaic"] == 10
    assert args["mosaic"] > 0 and args["epochs"] > args["close_mosaic"]
    assert args["patience"] == 0  # 不早停，最后 10 个 epoch 一定会跑到
    assert args["seed"] == 42 and args["deterministic"] is True
    assert args["data"] == str(tmp_path / "data.yaml")
    assert args["project"] == str(project_path("results/neu/det")) and args["name"] == "yolo11n"
    assert args["exist_ok"] is True and args["device"] == "0"
    assert pretrained_path(config) == project_path("results/neu/det/pretrained/yolo11n.pt")


def test_train_section_cannot_override_arguments_set_by_the_script(tmp_path):
    cfg = {**load_config("configs/neu.toml")["detector"]}
    cfg["train"] = {**cfg["train"], "project": "runs"}

    with pytest.raises(ValueError, match="project"):
        train_args(cfg, tmp_path / "data.yaml", tmp_path / "det" / "yolo11n", "0")
