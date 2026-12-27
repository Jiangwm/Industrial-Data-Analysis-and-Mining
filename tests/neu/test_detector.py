"""S3 质检部分的检测器：YOLO 检测器包装、部署阈值下的检出统计、YOLO11n 的训练参数与命令行检查。

不加载真实权重、不用 GPU：检测器换成返回固定结果的桩模型。
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image
import pytest

from idam.config import load_config
from idam.neu.det_eval import BACKGROUND, TruthBox, deployment_summary, deployment_totals, match_detections
from idam.neu.detector import DetectedBox, YoloDetector
from idam.neu.metadata import CLASS_ID, CLASS_NAMES
from idam.neu.train_detector import main, pretrained_path, run_dir, train_args

THRESHOLDS = {"conf": 0.25, "iou": 0.5, "imgsz": 416}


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


DETECTOR_CONFIG = """
cls_dir = "{root}/NEU-CLS"
det_dir = "{root}/NEU-DET"
results_dir = "{results}"
split_seed = 1

[detector]
name = "run_a"
weights = "coco_x.pt"
imgsz = 320
conf = 0.3
iou = 0.6
match_iou = 0.5
fps_warmup = 2

[detector.train]
epochs = 7
batch = 4
patience = 0
close_mosaic = 2
seed = 3
{extra}
"""


@pytest.fixture
def write_config(tmp_path):
    """在临时目录写一个检测配置，返回 (配置文件路径, results_dir)；extra 追加到 [detector.train]。"""

    def write(extra: str = ""):
        path, results = tmp_path / "neu.toml", tmp_path / "results"
        path.write_text(DETECTOR_CONFIG.format(root=(tmp_path / "NEU").as_posix(), results=results.as_posix(),
                                               extra=extra), encoding="utf-8")
        return path, results

    return write


def test_detect_returns_defect_class_names_confidence_and_pixel_boxes_sorted_by_confidence():
    model = FakeYolo([(5, 0.4, 10, 20, 30, 180), (4, 0.9, 0.5, 1.5, 100, 120)])
    detector = YoloDetector(model, conf=0.3, iou=0.6, imgsz=416, device="cpu")

    boxes = detector.detect(np.zeros((200, 200, 3), dtype=np.uint8))

    # 类别 ID 4、5 按 CLASS_NAMES 对应轧入氧化皮、划痕
    assert boxes == [
        DetectedBox("rolled-in_scale", 0.9, 0.5, 1.5, 100.0, 120.0),
        DetectedBox("scratches", 0.4, 10.0, 20.0, 30.0, 180.0),
    ]
    kwargs = model.calls[0][1]
    assert (kwargs["conf"], kwargs["iou"], kwargs["imgsz"], kwargs["device"]) == (0.3, 0.6, 416, "cpu")
    assert detector.last_speed == {"preprocess": 0.1, "inference": 1.0, "postprocess": 0.2}
    assert boxes[0].to_dict() == {"defect_class": "rolled-in_scale", "confidence": 0.9,
                                  "x1": 0.5, "y1": 1.5, "x2": 100.0, "y2": 120.0}


def test_detector_from_config_uses_the_detector_section_thresholds(write_config):
    config = load_config(write_config()[0])
    model = FakeYolo([])

    detector = YoloDetector.from_config(model, config["detector"], device="cpu")
    detector.detect(np.zeros((200, 200, 3), dtype=np.uint8))

    assert (detector.conf, detector.iou, detector.imgsz, detector.device) == (0.3, 0.6, 320, "cpu")
    kwargs = model.calls[0][1]
    assert (kwargs["conf"], kwargs["iou"], kwargs["imgsz"]) == (0.3, 0.6, 320)


def test_detect_returns_empty_list_without_detections():
    assert YoloDetector(FakeYolo([]), **THRESHOLDS).detect(np.zeros((200, 200, 3), dtype=np.uint8)) == []


def test_grayscale_inputs_are_given_three_channels(tmp_path):
    model = FakeYolo([])
    detector = YoloDetector(model, **THRESHOLDS)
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
        YoloDetector(FakeYolo([], names=[f"c{i}" for i in range(6)]), **THRESHOLDS)


def test_missing_weights_file_is_reported_without_downloading(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_detector"):
        YoloDetector(tmp_path / "weights" / "best.pt", **THRESHOLDS)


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

    matrix = match_detections(truth, detections, iou_thres=0.5)

    assert matrix[CLASS_ID["patches"], CLASS_ID["patches"]] == 1
    assert matrix[CLASS_ID["crazing"], CLASS_ID["rolled-in_scale"]] == 1
    assert matrix[CLASS_ID["scratches"], BACKGROUND] == 1
    assert matrix[BACKGROUND, CLASS_ID["inclusion"]] == 1
    assert matrix.sum() == 4


def test_each_truth_box_is_claimed_once_by_the_most_confident_detection():
    truth = [TruthBox("inclusion", 0, 0, 50, 100)]
    detections = [det("scratches", 0.3, 0, 0, 50, 100), det("inclusion", 0.6, 0, 5, 50, 100)]

    matrix = match_detections(truth, detections)

    i, s = CLASS_ID["inclusion"], CLASS_ID["scratches"]
    assert matrix[i, i] == 1  # 置信度高的检出框先认领
    assert matrix[BACKGROUND, s] == 1  # 重复的框算误检
    assert matrix[i, BACKGROUND] == 0


def test_detection_below_the_iou_threshold_does_not_match():
    truth = [TruthBox("patches", 0, 0, 100, 100)]

    matrix = match_detections(truth, [det("patches", 0.9, 50, 0, 150, 100)], iou_thres=0.5)  # IoU = 1/3

    p = CLASS_ID["patches"]
    assert matrix[p, BACKGROUND] == 1 and matrix[BACKGROUND, p] == 1 and matrix[p, p] == 0


def example_matrix():
    matrix = np.zeros((7, 7), dtype=int)
    matrix[0, 0], matrix[0, 4], matrix[0, BACKGROUND] = 6, 1, 3   # 龟裂 10 个标注框：检对 6、检成轧入氧化皮 1、漏检 3
    matrix[4, 4], matrix[BACKGROUND, 4] = 2, 1                    # 轧入氧化皮 2 个都检对，另有 1 个误检
    return matrix


def test_deployment_summary_rates_per_defect_class():
    summary = deployment_summary(example_matrix()).set_index("defect_class")

    crazing, scale = summary.loc["crazing"], summary.loc["rolled-in_scale"]
    assert (crazing["n_boxes"], crazing["correct"], crazing["wrong_class"], crazing["missed"]) == (10, 6, 1, 3)
    assert crazing["recall"] == pytest.approx(0.6) and crazing["precision"] == pytest.approx(1.0)
    assert (scale["n_detected"], scale["false_positive"]) == (4, 1)
    assert scale["recall"] == pytest.approx(1.0) and scale["precision"] == pytest.approx(0.5)
    assert summary.loc["patches", "n_boxes"] == 0 and pd.isna(summary.loc["patches", "recall"])


def test_deployment_totals_over_all_classes_use_the_same_rates():
    totals = deployment_totals(example_matrix())

    assert (totals["n_boxes"], totals["n_detected"], totals["correct"]) == (12, 10, 8)
    assert totals["recall"] == pytest.approx(8 / 12) and totals["precision"] == pytest.approx(0.8)

    only_missed = np.zeros((7, 7), dtype=int)
    only_missed[0, BACKGROUND] = 3
    totals = deployment_totals(only_missed)
    assert totals["recall"] == 0.0 and np.isnan(totals["precision"])  # 没有检出框时精确率无定义


# ---------- 训练参数 ----------

def test_train_section_is_passed_through_with_data_size_and_output_set_by_the_script(write_config, tmp_path):
    config_path, results = write_config()
    config = load_config(config_path)

    args = train_args(config["detector"], tmp_path / "data.yaml", run_dir(config), "0")

    assert (args["imgsz"], args["close_mosaic"], args["epochs"], args["seed"]) == (320, 2, 7, 3)
    assert args["data"] == str(tmp_path / "data.yaml")
    assert args["project"] == str(results / "det") and args["name"] == "run_a"
    assert args["exist_ok"] is True and args["device"] == "0"
    assert pretrained_path(config) == results / "det" / "pretrained" / "coco_x.pt"


def test_project_config_runs_the_epochs_without_mosaic(tmp_path):
    config = load_config("configs/neu.toml")

    args = train_args(config["detector"], tmp_path / "data.yaml", run_dir(config), "0")

    assert args["mosaic"] > 0 and 0 < args["close_mosaic"] < args["epochs"]
    assert args["patience"] == 0  # 不早停，最后 close_mosaic 个 epoch 一定会跑到


@pytest.mark.parametrize("extra, key", [('project = "runs"', "project"), ('split = "test"', "split")])
def test_train_section_cannot_override_arguments_set_by_the_script(write_config, tmp_path, extra, key):
    cfg = load_config(write_config(extra)[0])["detector"]

    with pytest.raises(ValueError, match=key):
        train_args(cfg, tmp_path / "data.yaml", tmp_path / "det" / "run_a", "0")


def test_command_line_rejects_validating_on_the_test_set_before_touching_data(write_config):
    config_path, results = write_config('split = "test"')

    with pytest.raises(SystemExit, match="错误.*split"):
        main(["--config", str(config_path), "--device", "cpu"])

    assert not results.exists()


def test_eval_only_does_not_rebuild_a_missing_dataset(write_config):
    config_path, results = write_config()
    best = results / "det" / "run_a" / "weights" / "best.pt"
    best.parent.mkdir(parents=True)
    best.write_bytes(b"weights")

    with pytest.raises(SystemExit, match="找不到.*export_yolo"):
        main(["--config", str(config_path), "--eval-only", "--device", "cpu"])

    assert sorted(p.name for p in results.iterdir()) == ["det"]  # 没有生成 split.csv 或 yolo/
