"""在 NEU-DET 上训练 YOLO11n，并在测试集上评估与测速（工单 #11）。

用法（在项目根目录）：
    conda run -n agents python -m idam.neu.train_detector                         # 转换数据 → 训练 → 评估 → 测速
    conda run -n agents python -m idam.neu.train_detector --epochs 3 --name try   # 快速试跑，输出到 det/try/
    conda run -n agents python -m idam.neu.train_detector --eval-only             # 不训练、不转换，用已有 best.pt 重新评估

训练时先按共用划分表重新生成 YOLO 数据集（同 python -m idam.neu.export_yolo，会改写 <results_dir>/split.csv
与 <results_dir>/yolo/），超参数在 configs/neu.toml 的 [detector]。训练前删除旧的输出目录 <results_dir>/det/<name>/，
然后写入：
    weights/best.pt、last.pt     Ultralytics 训练输出；best.pt 为验证集 mAP@0.5:0.95 最高的 epoch，供质检智能体加载
    results.csv、results.png      每个 epoch 的训练损失与验证集指标；args.yaml 为完整的训练参数
    val/、test/                  best.pt 在验证集、测试集上的评估图（PR 曲线、混淆矩阵等，Ultralytics 生成）
    metrics.json                 验证集与测试集的 mAP@0.5、mAP@0.5:0.95、各类 AP，部署阈值下的检出统计，
                                 推理 FPS 与测速方法，训练用时与配置
    per_class.csv                测试集各缺陷类别的图片数、框数、P、R、AP50、AP50-95
    deployment.csv               测试集上置信度 ≥ conf 的框与标注框匹配后，各缺陷类别的正确检出、检错类别、漏检、误检
    test_predictions.csv         测试集每个检出框（置信度 ≥ conf）
    deployment_confusion_matrix.png、predictions.jpg

--eval-only 不训练，也不重新生成数据：用 <results_dir>/det/<name>/weights/best.pt 在已有的 <results_dir>/yolo/
与 split.csv 上评估和测速，不改写这两者；它们不存在或互相不一致时报错，需先运行 python -m idam.neu.export_yolo。
评估结果（val/、test/、metrics.json 及以下各文件）写回 <results_dir>/det/<name>/，metrics.json 中的 training
沿用上一次的记录，权重与训练输出不变。
"""

import argparse
import json
from pathlib import Path
import shutil
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from PIL import Image
import torch
import ultralytics
from ultralytics import YOLO

from idam.config import load_config, project_path, project_relative
from idam.neu.det_eval import BACKGROUND, deployment_summary, deployment_totals, match_detections, truth_boxes
from idam.neu.detector import DetectedBox, YoloDetector
from idam.neu.export_yolo import data_yaml_path, export_from_config, read_exported
from idam.neu.metadata import CLASS_NAMES, CLASS_ZH
from idam.plotting import plot_confusion_matrix, use_chinese_font
from idam.training import device_name, resolve_device

DEFAULT_CONFIG = "configs/neu.toml"
# 由 train_detector 设置、不能出现在 [detector.train] 中的 Ultralytics 参数。split 决定训练中每个 epoch 的验证
# 与 best.pt 的选择用哪个子集，固定为 Ultralytics 默认的 val，不能改成 test。
RESERVED_TRAIN_ARGS = ("model", "data", "imgsz", "project", "name", "exist_ok", "device", "resume", "split")
FPS_INCLUDES = (
    "batch 1，图片预先解码到内存（不含读盘与 JPEG 解码）；每张图计时 YoloDetector.detect 的完整调用："
    "预处理（letterbox 缩放到 imgsz、归一化、拷到 GPU）+ 前向推理 + NMS 后处理 + 结果转为框列表；"
    "前后各做一次 CUDA 同步，FPS = 图片数 / 总用时"
)


def ultralytics_device(device: torch.device) -> str:
    """torch.device → Ultralytics 的 device 参数（"0"、"cpu"）。"""
    return str(device.index or 0) if device.type == "cuda" else "cpu"


def run_dir(config: dict, name: str | None = None) -> Path:
    return project_path(config["results_dir"]) / "det" / (name or config["detector"]["name"])


def pretrained_path(config: dict) -> Path:
    """COCO 预训练权重的位置；不存在时 Ultralytics 会下载到这里（而不是当前目录）。"""
    return project_path(config["results_dir"]) / "det" / "pretrained" / config["detector"]["weights"]


def train_args(cfg: dict, data_yaml: Path, out_dir: Path, device: str) -> dict:
    """[detector] 配置 → model.train() 的参数：[detector.train] 原样传入，再加上数据、输入尺寸和输出目录。

    [detector.train] 含 RESERVED_TRAIN_ARGS 中的参数时报 ValueError。
    """
    clash = sorted(set(cfg["train"]) & set(RESERVED_TRAIN_ARGS))
    if clash:
        raise ValueError(f"[detector.train] 不能设置 {clash}，这些参数由 train_detector 决定")
    return {
        **cfg["train"],
        "data": str(data_yaml), "imgsz": cfg["imgsz"], "device": device,
        "project": str(out_dir.parent), "name": out_dir.name, "exist_ok": True,
    }


def training_summary(out_dir: Path, seconds: float) -> dict:
    """由 results.csv 得到训练的 epoch 数、最优 epoch（验证集 mAP@0.5:0.95 最高，同分取靠后者，与 best.pt 一致）与用时。"""
    history = pd.read_csv(out_dir / "results.csv")
    history.columns = history.columns.str.strip()
    fitness = history["metrics/mAP50-95(B)"]
    best = history.loc[fitness[fitness == fitness.max()].index[-1]]
    return {
        "epochs_trained": int(history["epoch"].iloc[-1]),
        "best_epoch": int(best["epoch"]),
        "best_val_map50_95_during_training": float(best["metrics/mAP50-95(B)"]),
        "best_val_map50_during_training": float(best["metrics/mAP50(B)"]),
        "epoch_seconds_total": float(history["time"].iloc[-1]),
        "train_call_seconds": seconds,
    }


def evaluate(weights: Path, data_yaml: Path, subset: str, out_dir: Path, cfg: dict, device: str) -> dict:
    """用 Ultralytics 在 subset 上评估（conf = 0.001、NMS IoU = 0.7，FP32），图保存到 out_dir/subset/。"""
    validation = YOLO(str(weights)).val(
        data=str(data_yaml), split=subset, imgsz=cfg["imgsz"], batch=cfg["train"]["batch"], device=device,
        workers=0, plots=True, project=str(out_dir), name=subset, exist_ok=True,
    )
    box, index = validation.box, list(validation.box.ap_class_index)
    per_class = []
    for c, name in enumerate(CLASS_NAMES):
        p, r, ap50, ap50_95 = box.class_result(index.index(c)) if c in index else (0.0, 0.0, 0.0, 0.0)
        per_class.append({
            "defect_class": name, "zh": CLASS_ZH[name],
            "n_images": int(validation.nt_per_image[c]), "n_boxes": int(validation.nt_per_class[c]),
            "precision": float(p), "recall": float(r), "ap50": float(ap50), "ap50_95": float(ap50_95),
        })
    return {
        "subset": subset, "n_boxes": int(validation.nt_per_class.sum()),
        "precision": float(box.mp), "recall": float(box.mr),
        "map50": float(box.map50), "map75": float(box.map75), "map50_95": float(box.map),
        "per_class": per_class,
        "speed_ms_per_image": {k: float(v) for k, v in validation.speed.items()},
        "plots_dir": project_relative(out_dir / subset),
        "note": "Ultralytics val：conf=0.001、NMS IoU=0.7、FP32；P、R 为各类 F1 最大处的值",
    }


def load_image(path: Path) -> np.ndarray:
    """读成 3 通道 uint8 数组（NEU-DET 的 JPG 内容为灰度，三个通道相同）。"""
    with Image.open(path) as image:
        return np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])


def predict_and_time(detector: YoloDetector, images: list[np.ndarray], warmup: int) -> tuple[dict, list[list[DetectedBox]]]:
    """先在前 warmup 张图上预热，再逐张（batch 1）检测全部图片并计时；返回测速结果与每张图的检出框。"""
    cuda = torch.cuda.is_available() and detector.device != "cpu"
    for image in images[:warmup]:
        detector.detect(image)
    if cuda:
        torch.cuda.synchronize()
    detections, stages = [], []
    start = time.perf_counter()
    for image in images:
        detections.append(detector.detect(image))
        stages.append(detector.last_speed)
    if cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    fps = {
        "fps": len(images) / elapsed, "ms_per_image": 1000 * elapsed / len(images),
        "n_images": len(images), "warmup_images": warmup, "batch": 1,
        "imgsz": detector.imgsz, "half": False, "conf": detector.conf, "iou": detector.iou,
        "stages_ms_per_image": {k: float(np.mean([s[k] for s in stages])) for k in stages[0]},
        "includes": FPS_INCLUDES,
    }
    return fps, detections


def plot_predictions(samples: list[tuple[str, np.ndarray, list, list[DetectedBox]]], ncols: int) -> Figure:
    """测试集样例：绿框为标注，红框为检出（类别与置信度）。samples 按缺陷类别顺序排列，每类 ncols 张。"""
    use_chinese_font()
    nrows = -(-len(samples) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.75 * nrows), squeeze=False)
    for ax, (image_id, image, truth, detected) in zip(axes.flat, samples):
        ax.imshow(image[:, :, 0], cmap="gray", vmin=0, vmax=255)
        for t in truth:
            ax.add_patch(plt.Rectangle((t.x1, t.y1), t.x2 - t.x1, t.y2 - t.y1, fill=False, color="lime", lw=1.2))
        for d in detected:
            ax.add_patch(plt.Rectangle((d.x1, d.y1), d.x2 - d.x1, d.y2 - d.y1, fill=False, color="red", lw=1.0, ls="--"))
            ax.text(d.x1 + 1, d.y1 + 1, f"{CLASS_ZH[d.defect_class]} {d.confidence:.2f}", color="white", fontsize=6,
                    va="top", bbox={"facecolor": "red", "alpha": 0.6, "pad": 0.5, "lw": 0})
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(f"{image_id}（标注 {len(truth)}，检出 {len(detected)}）", fontsize=7)
    for ax in list(axes.flat)[len(samples):]:
        ax.set_visible(False)
    fig.suptitle("YOLO11n 测试集检测样例（绿：标注框；红虚线：检出框）")
    fig.tight_layout()
    return fig


def _none_if_nan(record: dict) -> dict:
    """NaN（分母为 0 的比率）→ None，写入 JSON 时为 null。"""
    return {k: None if isinstance(v, float) and np.isnan(v) else v for k, v in record.items()}


def evaluate_deployment(test: pd.DataFrame, cfg: dict, out_dir: Path, device: str) -> dict:
    """测速，并按部署阈值统计测试集的检出情况，写 deployment.csv、test_predictions.csv 与两张图。"""
    detector = YoloDetector.from_config(out_dir / "weights" / "best.pt", cfg, device=device)
    images = [load_image(Path(p)) for p in test["det_image"]]
    fps, detections = predict_and_time(detector, images, cfg["fps_warmup"])

    truths = [truth_boxes(xml, image) for xml, image in zip(test["det_annotation"], test["det_image"])]
    matrix = sum(match_detections(t, d, cfg["match_iou"]) for t, d in zip(truths, detections))
    summary = deployment_summary(matrix)
    summary.to_csv(out_dir / "deployment.csv", index=False)
    pd.DataFrame(
        [{"image_id": i, **d.to_dict()} for i, dets in zip(test["image_id"], detections) for d in dets],
        columns=["image_id", "defect_class", "confidence", "x1", "y1", "x2", "y2"],
    ).to_csv(out_dir / "test_predictions.csv", index=False)

    labels = [CLASS_ZH[c] for c in CLASS_NAMES] + ["背景"]
    fig = plot_confusion_matrix(
        matrix, labels, f"测试集检出框与标注框匹配（conf ≥ {cfg['conf']}，IoU > {cfg['match_iou']}）")
    fig.axes[0].set(xlabel="检出类别（背景 = 漏检）", ylabel="标注类别（背景 = 误检）")
    fig.savefig(out_dir / "deployment_confusion_matrix.png", dpi=150)
    plt.close(fig)

    rng = np.random.default_rng(0)
    picks = [i for name in CLASS_NAMES
             for i in sorted(rng.choice(np.flatnonzero(test["defect_class"].to_numpy() == name), 3, replace=False))]
    fig = plot_predictions([(test["image_id"].iloc[i], images[i], truths[i], detections[i]) for i in picks], ncols=6)
    fig.savefig(out_dir / "predictions.jpg", dpi=150)
    plt.close(fig)

    return {
        "fps": fps,
        "deployment": {
            "conf": cfg["conf"], "nms_iou": cfg["iou"], "match_iou": cfg["match_iou"],
            **_none_if_nan(deployment_totals(matrix)),
            "images_without_detection": sum(not d for d in detections),
            "per_class": [_none_if_nan(row) for row in summary.to_dict(orient="records")],
            "confusion_matrix": matrix.tolist(),
            "confusion_matrix_layout": "行为标注类别、列为检出类别，按 CLASS_NAMES 顺序，最后一行 / 列为背景（行：误检，列：漏检）",
        },
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="NEU-DET 上训练并评估 YOLO11n")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"配置文件（默认 {DEFAULT_CONFIG}）")
    parser.add_argument("--epochs", type=int, help="覆盖 [detector.train] 的 epochs（快速试跑）")
    parser.add_argument("--name", help="输出子目录名，默认取 [detector] 的 name")
    parser.add_argument(
        "--eval-only", action="store_true",
        help="不训练、不重新生成数据：用已有的 weights/best.pt 在已有的 <results_dir>/yolo/ 上评估和测速，"
             "不改写 split.csv 与 yolo/；数据集不存在或与 split.csv 不一致时报错（先运行 python -m idam.neu.export_yolo）")
    parser.add_argument("--device", default="cuda", help="训练设备，默认 cuda；没有 GPU 时须显式指定 --device cpu")
    args = parser.parse_args(argv)
    torch_device = resolve_device(args.device)
    device = ultralytics_device(torch_device)

    config = load_config(args.config)
    cfg = {**config["detector"], "train": dict(config["detector"]["train"])}
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    out_dir = run_dir(config, args.name)
    best = out_dir / "weights" / "best.pt"

    previous = out_dir / "metrics.json"
    if args.eval_only:
        if not best.is_file():
            raise SystemExit(f"错误：找不到 {best}，请先不带 --eval-only 训练")
        split, data_yaml = read_exported(config)
        training = json.loads(previous.read_text(encoding="utf-8"))["training"] if previous.exists() else None
    else:
        try:
            train_cfg = train_args(cfg, data_yaml_path(config), out_dir, device)
        except ValueError as e:
            raise SystemExit(f"错误：{e}") from None
        split, data_yaml = export_from_config(config)
        if out_dir.exists():
            shutil.rmtree(out_dir)
        weights = pretrained_path(config)
        weights.parent.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(weights))
        start = time.perf_counter()
        model.train(**train_cfg)
        training = training_summary(out_dir, time.perf_counter() - start)

    metrics = {
        "model": cfg["name"], "weights": project_relative(best), "data": project_relative(data_yaml),
        "imgsz": cfg["imgsz"], "device_name": device_name(torch_device),
        "training": training,
        "test": evaluate(best, data_yaml, "test", out_dir, cfg, device),
        "val": evaluate(best, data_yaml, "val", out_dir, cfg, device),
        **evaluate_deployment(split[split["subset"] == "test"].reset_index(drop=True), cfg, out_dir, device),
        "config": cfg,
        "versions": {"ultralytics": ultralytics.__version__, "torch": torch.__version__},
    }
    pd.DataFrame(metrics["test"]["per_class"]).to_csv(out_dir / "per_class.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    test, fps = metrics["test"], metrics["fps"]
    print(pd.DataFrame(test["per_class"]).to_string(index=False))
    print(f"测试集 mAP@0.5 {test['map50']:.4f}，mAP@0.5:0.95 {test['map50_95']:.4f}；"
          f"推理 {fps['fps']:.1f} FPS（{fps['ms_per_image']:.2f} ms/张，batch 1，imgsz {fps['imgsz']}）")
    print(f"已写入 {out_dir}")
    return metrics


if __name__ == "__main__":
    main()
