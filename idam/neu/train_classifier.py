"""在 NEU-CLS 上微调 ResNet-18 / EfficientNet-B0。

用法（在项目根目录）：
    conda run -n agents python -m idam.neu.train_classifier                    # 配置中的全部模型
    conda run -n agents python -m idam.neu.train_classifier --model resnet18   # 只训练一个
    conda run -n agents python -m idam.neu.train_classifier --epochs 2         # 快速试跑

按共用划分表训练（train）、按验证集准确率选最优 epoch（val，同分取验证损失更低者）、在测试集上评估（test）。
每个模型输出到 <results_dir>/cls/<模型>/：
    best.pt                最优权重与元数据
    history.csv、train.log 每个 epoch 的损失、准确率与用时
    metrics.json           测试集 Accuracy、Macro-F1、6×6 混淆矩阵、各类指标、误判清单
    confusion_matrix.png、training_curves.png
所有模型训练完后汇总到 <results_dir>/cls/summary.csv；本次使用的划分表同时写入 <results_dir>/split.csv。
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from idam.config import load_config, project_path
from idam.evaluation import classification_metrics, confusion_between
from idam.neu.classifier_data import INPUT_SIZE, NeuClsDataset
from idam.neu.dataset import SUBSETS
from idam.neu.export_split import split_from_config, write_split
from idam.neu.metadata import CLASS_NAMES, CLASS_ZH
from idam.neu.models import CLASSIFIERS, build_classifier
from idam.plotting import plot_confusion_matrix, plot_training_curves
from idam.training import Logger, adamw, fit, resolve_device, run_epoch, set_seed

DEFAULT_CONFIG = "configs/neu.toml"


def make_datasets(split: pd.DataFrame) -> dict[str, NeuClsDataset]:
    """划分表 → {子集: 数据集}，图片读入内存；只有 train 子集做增强。"""
    return {s: NeuClsDataset(split[split["subset"] == s], train=(s == "train")) for s in SUBSETS}


def make_loaders(datasets: dict[str, NeuClsDataset], cfg: dict, device: torch.device) -> dict[str, DataLoader]:
    """train 按 cfg["seed"] 打乱，val、test 按划分表顺序。"""
    generator = torch.Generator().manual_seed(cfg["seed"])
    return {
        s: DataLoader(
            ds, batch_size=cfg["batch_size"], shuffle=(s == "train"), generator=generator if s == "train" else None,
            num_workers=cfg["num_workers"], pin_memory=device.type == "cuda",
        )
        for s, ds in datasets.items()
    }


def use_amp(cfg: dict, device: torch.device) -> bool:
    """cfg["amp"] 为真且在 GPU 上训练时用混合精度。"""
    return bool(cfg["amp"]) and device.type == "cuda"


def list_misclassified(image_ids: list[str], labels: list[int], preds: list[int]) -> list[dict]:
    """预测类别与真实类别不同的图片：[{"image_id", "true", "pred"}]，类别为英文名，按 image_ids 的顺序。"""
    return [
        {"image_id": image_id, "true": CLASS_NAMES[t], "pred": CLASS_NAMES[p]}
        for image_id, t, p in zip(image_ids, labels, preds) if t != p
    ]


def train_one(name: str, split: pd.DataFrame, cfg: dict, out_dir: Path, device: torch.device) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(out_dir / "train.log")
    set_seed(cfg["seed"])
    amp = use_amp(cfg, device)

    datasets = make_datasets(split)
    loaders = make_loaders(datasets, cfg, device)

    model = build_classifier(name, len(CLASS_NAMES)).to(device)
    optimizer = adamw(model, cfg)
    criterion = nn.CrossEntropyLoss()

    def save_best(epoch: int, val_acc: float, val_loss: float) -> None:
        torch.save(
            {"model": name, "state_dict": model.state_dict(), "class_names": list(CLASS_NAMES),
             "input_size": INPUT_SIZE, "epoch": epoch},
            out_dir / "best.pt",
        )

    log(f"[{name}] 设备 {device}（AMP={amp}），train/val/test = "
        f"{len(datasets['train'])}/{len(datasets['val'])}/{len(datasets['test'])} 张，{cfg['epochs']} epochs")
    result = fit(name, model, loaders, criterion, optimizer, cfg["epochs"], device, log, save_best, amp=amp)
    history, best_epoch = result.history, result.best_epoch
    history.to_csv(out_dir / "history.csv", index=False)

    checkpoint = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    test = run_epoch(model, loaders["test"], criterion, device, amp=amp)
    test_loss, labels, preds = test.loss, test.labels, test.preds

    metrics = classification_metrics(labels, preds, CLASS_NAMES)
    metrics.update({
        "model": name,
        "best_epoch": best_epoch,
        "best_val_acc": result.best_val_acc,
        "best_val_loss": result.best_val_loss,
        "test_loss": test_loss,
        "crazing_vs_rolled_in_scale": confusion_between(metrics, "crazing", "rolled-in_scale"),
        "misclassified": list_misclassified(datasets["test"].image_ids, labels, preds),
        "config": cfg,
    })
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    zh_labels = [CLASS_ZH[c] for c in CLASS_NAMES]
    for filename, fig in (
        ("confusion_matrix.png", plot_confusion_matrix(
            metrics["confusion_matrix"], zh_labels,
            f"{name} 测试集混淆矩阵（Acc {metrics['accuracy']:.4f}，Macro-F1 {metrics['macro_f1']:.4f}）")),
        ("training_curves.png", plot_training_curves(history, f"{name} 训练曲线（最优 epoch {best_epoch}）")),
    ):
        fig.savefig(out_dir / filename, dpi=150)
        plt.close(fig)

    log(f"[{name}] 最优 epoch {best_epoch}：测试集 Accuracy {metrics['accuracy']:.4f}，"
        f"Macro-F1 {metrics['macro_f1']:.4f}，误判 {len(metrics['misclassified'])} 张，"
        f"龟裂↔轧入氧化皮 {metrics['crazing_vs_rolled_in_scale']}")
    log.close()
    return metrics


def write_summary(cls_dir: Path) -> Path:
    rows = []
    for metrics_path in sorted(cls_dir.glob("*/metrics.json")):
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        rows.append({
            "model": m["model"], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
            "n_test": m["n_samples"], "n_misclassified": len(m["misclassified"]),
            "best_epoch": m["best_epoch"], "best_val_acc": m["best_val_acc"],
            **m["crazing_vs_rolled_in_scale"],
        })
    out_path = cls_dir / "summary.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="NEU-CLS 分类模型微调")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"配置文件（默认 {DEFAULT_CONFIG}）")
    parser.add_argument("--model", choices=CLASSIFIERS, action="append", help="要训练的模型，可重复；默认取配置")
    parser.add_argument("--epochs", type=int, help="覆盖配置中的 epochs")
    parser.add_argument("--device", default="cuda", help="训练设备，默认 cuda；没有 GPU 时须显式指定 --device cpu")
    args = parser.parse_args(argv)
    device = resolve_device(args.device)

    config = load_config(args.config)
    cfg = dict(config["classifier"])
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    model_names = args.model or cfg.pop("models")
    cfg.pop("models", None)

    try:
        split = split_from_config(config)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"错误：{e}") from None
    results_dir = project_path(config["results_dir"])
    write_split(split, results_dir / "split.csv")
    cls_dir = results_dir / "cls"

    for name in model_names:
        train_one(name, split, cfg, cls_dir / name, device)
    print(pd.read_csv(write_summary(cls_dir)).to_string(index=False))


if __name__ == "__main__":
    main()
