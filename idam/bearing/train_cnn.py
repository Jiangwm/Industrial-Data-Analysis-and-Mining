"""在原始双通道波形上训练 1D-CNN 失效部位分类器（GPU）。

用法（在项目根目录）：
    conda run -n agents python -m idam.bearing.train_cnn
    conda run -n agents python -m idam.bearing.train_cnn --split fixed_bearing
    conda run -n agents python -m idam.bearing.train_cnn --epochs 5      # 快速试跑

快照与随机森林 / SVM 基线相同：划分方案的 train 子集（训练轴承 20%~55% 寿命进度，每个轴承最多 200 个）
训练，test 子集（55%~70%）测试。每个训练轴承训练窗口中时间最晚的 val_fraction 作为验证集，按验证集
片段准确率选最优 epoch（同分取验证损失更低者），测试集只在最后评估一次。
每个快照的两个通道先除以所属轴承健康基线的 RMS；训练时按 train_stride 切成重叠片段，预测时按
predict_stride 切片，在快照内对各段 softmax 概率取平均。超参数在 configs/bearing.toml 的 [cnn]。
输出到 <results_dir>/cls/<split>/cnn1d/：
    best.pt                     最优权重、训练类别、健康基线与切片参数，用 CnnFailureLocationClassifier.load 加载
    train.log、history.csv      每个 epoch 的损失、片段准确率、学习率与用时
    metrics.json、predictions.csv、accuracy_over_progress.csv、confusion_matrix.png、accuracy_over_progress.png
                                与随机森林 / SVM 格式相同（train_classifier.write_results）
    training_curves.png
最后重写 <results_dir>/cls/<split>/summary.csv，cnn1d 与随机森林 / SVM 并列。
"""

import argparse
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from idam.bearing.cnn import MODEL_NAME, CnnFailureLocationClassifier, cnn_snapshot_table, load_signals
from idam.bearing.metadata import FAILURE_LOCATIONS
from idam.bearing.preprocessing import compute_health_baselines
from idam.bearing.splits import SPLIT_SCHEMES, get_split_scheme
from idam.bearing.train_classifier import write_results, write_summary
from idam.config import load_config, project_path
from idam.plotting import plot_training_curves
from idam.training import Logger, run_epoch, set_seed

DEFAULT_CONFIG = "configs/bearing.toml"
SUBSETS = ("train", "val", "test")


def _snapshot_accuracy(clf: CnnFailureLocationClassifier, signals: list[np.ndarray], rows: pd.DataFrame) -> float:
    pred = clf.predict(signals, rows["bearing_id"])["failure_location"].to_numpy()
    return float((pred == rows["failure_location"].to_numpy()).mean())


def _class_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    """与 scikit-learn 的 class_weight="balanced" 相同：n / (类别数 × 该类片段数)。"""
    counts = np.bincount(y, minlength=n_classes)
    return len(y) / (n_classes * counts)


def train_cnn(
    table: pd.DataFrame, signals: dict, baselines: pd.DataFrame, cfg: dict, bin_width: float,
    out_dir: Path, device: torch.device,
) -> dict:
    """训练并评估 1D-CNN，写出全部结果。table 为 cnn_snapshot_table 的输出，signals 为 {table 行索引: 原始快照}。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(out_dir / "train.log")
    set_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    amp = bool(cfg["amp"]) and device.type == "cuda"

    rows = {s: table[table["subset"] == s] for s in SUBSETS}
    sig = {s: [signals[i] for i in rows[s].index] for s in SUBSETS}
    fit_labels = pd.concat([rows["train"], rows["val"]])["failure_location"]
    classes = [c for c in FAILURE_LOCATIONS if c in set(fit_labels)]
    clf = CnnFailureLocationClassifier(
        classes, baselines, cfg["segment_length"], cfg["predict_stride"], cfg["dropout"]
    ).to(device)

    def segment_dataset(subset: str, stride: int | None) -> TensorDataset:
        x, ids = clf.segments(sig[subset], rows[subset]["bearing_id"], stride=stride)
        y = clf.class_indices(rows[subset]["failure_location"].to_numpy()[ids])
        return TensorDataset(torch.from_numpy(x), torch.from_numpy(y))

    datasets = {"train": segment_dataset("train", cfg["train_stride"]), "val": segment_dataset("val", None)}
    generator = torch.Generator().manual_seed(cfg["seed"])
    loaders = {
        s: DataLoader(ds, batch_size=cfg["batch_size"], shuffle=(s == "train"),
                      generator=generator if s == "train" else None, pin_memory=device.type == "cuda")
        for s, ds in datasets.items()
    }
    y_train = datasets["train"].tensors[1].numpy()
    weights = _class_weights(y_train, len(classes)) if cfg.get("class_weight") == "balanced" else None
    criterion = nn.CrossEntropyLoss(weight=None if weights is None else torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(clf.network.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    n_seg = {s: len(ds) for s, ds in datasets.items()}
    log(f"[{MODEL_NAME}] 设备 {device}（AMP={amp}），类别 {classes}，"
        f"快照 train/val/test = {len(rows['train'])}/{len(rows['val'])}/{len(rows['test'])}，"
        f"片段 train/val = {n_seg['train']}/{n_seg['val']}（{cfg['segment_length']} 点，"
        f"步长 {cfg['train_stride']}/{cfg['predict_stride']}），{cfg['epochs']} epochs")
    if weights is not None:
        log(f"[{MODEL_NAME}] 类别权重 " + "，".join(f"{c} {w:.3f}" for c, w in zip(classes, weights)))

    history, best_key, best_epoch = [], None, 0
    for epoch in range(1, cfg["epochs"] + 1):
        start = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc, _, _ = run_epoch(clf.network, loaders["train"], criterion, device, optimizer, scaler, amp)
        val_loss, val_acc, _, _ = run_epoch(clf.network, loaders["val"], criterion, device, amp=amp)
        scheduler.step()
        seconds = time.perf_counter() - start
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc, "lr": lr, "seconds": seconds})
        key = (val_acc, -val_loss)
        improved = best_key is None or key > best_key
        if improved:
            best_key, best_epoch = key, epoch
            clf.info = {"epoch": epoch, "split": out_dir.parent.name, "val_acc": val_acc, "val_loss": val_loss}
            clf.save(out_dir / "best.pt")
        log(f"[{MODEL_NAME}] epoch {epoch:2d}  train loss {train_loss:.4f} acc {train_acc:.4f}  "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}  {seconds:.1f}s{'  *' if improved else ''}")
    history = pd.DataFrame(history)
    history.to_csv(out_dir / "history.csv", index=False)

    best = CnnFailureLocationClassifier.load(out_dir / "best.pt", device)
    test_rows = rows["test"]
    pred = best.predict(sig["test"], test_rows["bearing_id"])
    pred.index = test_rows.index
    x_test, test_ids = best.segments(sig["test"], test_rows["bearing_id"])
    segment_pred = np.asarray(best.classes)[best.predict_segments(x_test).argmax(axis=1)]
    extra = {
        "n_train": len(rows["train"]),
        "train_accuracy": _snapshot_accuracy(best, sig["train"], rows["train"]),
        "n_val": len(rows["val"]),
        "val_accuracy": _snapshot_accuracy(best, sig["val"], rows["val"]),
        "segment_accuracy": float((segment_pred == test_rows["failure_location"].to_numpy()[test_ids]).mean()),
        "n_segments": {"train": n_seg["train"], "val": n_seg["val"], "test": len(x_test)},
        "classes": list(best.classes),
        "class_weights": None if weights is None else [float(w) for w in weights],
        "best_epoch": best_epoch,
        "best_val_segment_acc": best_key[0],
        "best_val_loss": -best_key[1],
        "train_seconds": float(history["seconds"].sum()),
        "device": str(device),
        "params": cfg,
    }
    metrics = write_results(MODEL_NAME, test_rows, pred, extra, bin_width, out_dir)

    fig = plot_training_curves(history, f"{MODEL_NAME} 训练曲线（片段级，最优 epoch {best_epoch}）")
    fig.savefig(out_dir / "training_curves.png", dpi=150)
    plt.close(fig)

    log(f"[{MODEL_NAME}] 最优 epoch {best_epoch}，训练 {extra['train_seconds']:.1f} s；训练 / 验证快照准确率 "
        f"{extra['train_accuracy']:.3f} / {extra['val_accuracy']:.3f}；测试片段准确率 {extra['segment_accuracy']:.3f}，"
        f"快照投票后 Accuracy {metrics['accuracy']:.3f}，Macro-F1 {metrics['macro_f1']:.3f}")
    log.close()
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="训练 1D-CNN 失效部位分类器")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"配置文件（默认 {DEFAULT_CONFIG}）")
    parser.add_argument("--split", choices=sorted(SPLIT_SCHEMES), help="划分方案，覆盖配置中的 split")
    parser.add_argument("--epochs", type=int, help="覆盖 [cnn] epochs")
    parser.add_argument("--device", default="cuda", help="训练设备，默认 cuda；没有 GPU 时须显式指定 --device cpu")
    args = parser.parse_args(argv)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("错误：未检测到可用的 CUDA GPU。请检查 PyTorch 是否为 CUDA 构建，或用 --device cpu 在 CPU 上训练。")

    config = load_config(args.config)
    cfg = dict(config["cnn"])
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    scheme = get_split_scheme(args.split or config["split"])
    data_root = project_path(config["data_root"])

    try:
        table = cnn_snapshot_table(data_root, scheme, cfg["val_fraction"])
        baselines = compute_health_baselines(data_root, dict.fromkeys(scheme.train_bearings + scheme.test_bearings))
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"错误：{e}") from None
    start = time.perf_counter()
    signals = dict(zip(table.index, load_signals(data_root, table)))
    print(f"划分方案：{scheme.name}，读取 {len(signals)} 个快照的原始信号 {time.perf_counter() - start:.1f} s")

    split_dir = project_path(config["results_dir"]) / "cls" / scheme.name
    train_cnn(table, signals, baselines, cfg, config["classifier"]["accuracy_bin_width"], split_dir / MODEL_NAME,
              torch.device(args.device))
    print(pd.read_csv(write_summary(split_dir)).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
