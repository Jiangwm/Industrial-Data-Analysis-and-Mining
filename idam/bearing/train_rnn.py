"""在连续快照的特征序列上训练 RNN / LSTM 失效部位分类器（GPU）。

用法（在项目根目录）：
    conda run -n agents python -m idam.bearing.train_rnn
    conda run -n agents python -m idam.bearing.train_rnn --model lstm --split fixed_bearing
    conda run -n agents python -m idam.bearing.train_rnn --epochs 5      # 快速试跑

序列终点与随机森林 / SVM 基线的快照相同：划分方案的 train 子集（训练轴承 20%~55% 寿命进度，每个轴承最多
200 个，超过时等间隔抽取）训练，test 子集（55%~70%）测试。每个终点的输入为同一轴承以它结尾的 seq_len 个
连续快照（idam.bearing.sequence），可以早于终点所在的窗口。每个训练轴承时间最晚的 val_fraction 终点作为
验证集，按验证准确率选最优 epoch（同分取验证损失更低者），测试集只在最后评估一次。
每个快照的特征先经特征预处理器（<results_dir>/preprocessor_<split>.joblib，与随机森林 / SVM 共用，不存在时
先按 [preprocessor] 拟合并保存），超参数在 configs/bearing.toml 的 [rnn]。
每个模型输出到 <results_dir>/cls/<split>/<rnn|lstm>/：
    model.joblib                SequenceFailureLocationClassifier（预处理器、健康基线与最优权重），
                                用 SequenceFailureLocationClassifier.load 加载
    train.log、history.csv      每个 epoch 的损失、准确率、学习率与用时
    metrics.json、predictions.csv、accuracy_over_progress.csv、confusion_matrix.png、accuracy_over_progress.png
                                与随机森林 / SVM 格式相同（train_classifier.write_results）；metrics.json 另有
                                n_padded（各子集需补齐的序列数）
    training_curves.png
    history_check.csv           测试终点只用最近 10、5、3、1 个快照（其余补齐）时的准确率与平均置信度，
                                训练中没有补齐的序列
最后重写 <results_dir>/cls/<split>/summary.csv，与随机森林 / SVM、cnn1d 并列。
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from idam.bearing.fit_preprocessor import load_or_fit
from idam.bearing.metadata import FAILURE_LOCATIONS
from idam.bearing.preprocessing import FeaturePreprocessor
from idam.bearing.sequence import (
    CELLS, HISTORY, SequenceFailureLocationClassifier, history_check_lengths, n_padded, sequence_split_table,
)
from idam.bearing.splits import SPLIT_SCHEMES, get_split_scheme
from idam.bearing.train_classifier import write_results, write_summary
from idam.config import load_config, project_path
from idam.plotting import plot_training_curves
from idam.training import (
    Logger, adamw_cosine, check_class_weight, class_weights, cross_entropy, device_name, fit, make_deterministic,
    resolve_device, set_seed,
)

DEFAULT_CONFIG = "configs/bearing.toml"
SUBSETS = ("train", "val", "test")
SECTION = "rnn"  # configs/bearing.toml 中的配置节


def _accuracy(clf: SequenceFailureLocationClassifier, table: pd.DataFrame, rows: pd.DataFrame) -> float:
    pred = clf.predict(table, ends=rows.index)["failure_location"].to_numpy()
    return float((pred == rows["failure_location"].to_numpy()).mean())


def history_check(clf: SequenceFailureLocationClassifier, table: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """以 rows 为终点、只用最近 k 个快照（k 取 history_check_lengths，其余用最早的一个补齐）时的结果，每个 k 一行：
    max_history、n、n_padded、accuracy、mean_confidence。等价于调用方只传入最近 k 个快照；训练中没有补齐的序列。"""
    out = []
    for k in history_check_lengths(clf.seq_len):
        pred = clf.predict(table, ends=rows.index, max_history=k)
        correct = pred["failure_location"].to_numpy() == rows["failure_location"].to_numpy()
        out.append({"max_history": k, "n": len(rows), "n_padded": int((pred["n_history"] < clf.seq_len).sum()),
                    "accuracy": float(correct.mean()), "mean_confidence": float(pred["confidence"].mean())})
    return pd.DataFrame(out)


def train_sequence_classifier(
    name: str, table: pd.DataFrame, preprocessor: FeaturePreprocessor, cfg: dict, bin_width: float,
    out_dir: Path, device: torch.device,
) -> dict:
    """训练并评估一个 RNN / LSTM，写出全部结果。table 为 sequence_split_table 的输出，name 为 "rnn" 或 "lstm"。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(out_dir / "train.log")
    set_seed(cfg["seed"])
    make_deterministic()

    rows = {s: table[table["subset"] == s] for s in SUBSETS}
    fit_labels = pd.concat([rows["train"], rows["val"]])["failure_location"]
    classes = [c for c in FAILURE_LOCATIONS if c in set(fit_labels)]
    clf = SequenceFailureLocationClassifier(
        name, preprocessor, classes, cfg["seq_len"], cfg["hidden_size"], cfg["num_layers"], cfg["dropout"]
    ).to(device)

    datasets = {
        s: TensorDataset(torch.from_numpy(clf.inputs(table, ends=rows[s].index)),
                         torch.from_numpy(clf.class_indices(rows[s]["failure_location"])))
        for s in ("train", "val")
    }
    generator = torch.Generator().manual_seed(cfg["seed"])
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=cfg["batch_size"], shuffle=True, generator=generator),
        "val": DataLoader(datasets["val"], batch_size=cfg["batch_size"]),
    }
    y_train = datasets["train"].tensors[1].numpy()
    weights = class_weights(cfg["class_weight"], y_train, len(classes), SECTION)
    criterion = cross_entropy(weights, device)
    optimizer, scheduler = adamw_cosine(clf.network, cfg)

    padded = {s: n_padded(table, rows[s].index, cfg["seq_len"]) for s in SUBSETS}
    n_params = sum(p.numel() for p in clf.network.parameters())
    log(f"[{name}] 设备 {device}，类别 {classes}，序列 train/val/test = "
        f"{len(rows['train'])}/{len(rows['val'])}/{len(rows['test'])}（每个 {cfg['seq_len']} 个快照 × "
        f"{clf.n_inputs} 维特征，需补齐的序列 {padded['train']}/{padded['val']}/{padded['test']}），"
        f"{n_params} 个参数，{cfg['epochs']} epochs")
    if weights is not None:
        log(f"[{name}] 类别权重 " + "，".join(f"{c} {w:.3f}" for c, w in zip(classes, weights)))

    def save_best(epoch: int, val_acc: float, val_loss: float) -> None:
        clf.info = {"epoch": epoch, "split": out_dir.parent.name, "val_acc": val_acc, "val_loss": val_loss}
        clf.save(out_dir / "model.joblib")

    result = fit(name, clf.network, loaders, criterion, optimizer, cfg["epochs"], device, log, save_best, scheduler=scheduler)
    history, best_epoch = result.history, result.best_epoch
    history.to_csv(out_dir / "history.csv", index=False)

    best = SequenceFailureLocationClassifier.load(out_dir / "model.joblib", device)
    test_rows = rows["test"]
    pred = best.predict(table, ends=test_rows.index).drop(columns="n_history")  # predictions.csv 与基线格式相同
    extra = {
        "n_train": len(rows["train"]),
        "train_accuracy": _accuracy(best, table, rows["train"]),
        "n_val": len(rows["val"]),
        "val_accuracy": _accuracy(best, table, rows["val"]),
        "seq_len": cfg["seq_len"],
        "n_inputs": best.n_inputs,
        "n_padded": padded,
        "n_parameters": n_params,
        "classes": list(best.classes),
        "class_weights": None if weights is None else [float(w) for w in weights],
        "best_epoch": best_epoch,
        "best_val_acc": result.best_val_acc,
        "best_val_loss": result.best_val_loss,
        "train_seconds": float(history["seconds"].sum()),
        "device": str(device),
        "device_name": device_name(device),
        "preprocessor_outputs": preprocessor.output_names,
        "params": cfg,
    }
    metrics = write_results(name, test_rows, pred, extra, bin_width, out_dir)
    checked = history_check(best, table, test_rows)
    checked.to_csv(out_dir / "history_check.csv", index=False)

    fig = plot_training_curves(history, f"{name} 训练曲线（序列级，最优 epoch {best_epoch}）")
    fig.savefig(out_dir / "training_curves.png", dpi=150)
    plt.close(fig)

    log(f"[{name}] 最优 epoch {best_epoch}，训练 {extra['train_seconds']:.1f} s；训练 / 验证准确率 "
        f"{extra['train_accuracy']:.3f} / {extra['val_accuracy']:.3f}；测试 Accuracy {metrics['accuracy']:.3f}，"
        f"Macro-F1 {metrics['macro_f1']:.3f}")
    log(f"[{name}] 只用最近几个快照时的测试准确率（history_check.csv）：" + "，".join(
        f"{r.max_history} 个 {r.accuracy:.3f}（平均置信度 {r.mean_confidence:.3f}）" for r in checked.itertuples()))
    log.close()
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="训练 RNN / LSTM 失效部位分类器")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"配置文件（默认 {DEFAULT_CONFIG}）")
    parser.add_argument("--split", choices=sorted(SPLIT_SCHEMES), help="划分方案，覆盖配置中的 split")
    parser.add_argument("--model", choices=CELLS, action="append", help="要训练的模型，可重复；默认取 [rnn] models")
    parser.add_argument("--epochs", type=int, help="覆盖 [rnn] epochs")
    parser.add_argument("--device", default="cuda", help="训练设备，默认 cuda；没有 GPU 时须显式指定 --device cpu")
    args = parser.parse_args(argv)
    device = resolve_device(args.device)

    config = load_config(args.config)
    cfg = dict(config[SECTION])
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    scheme = get_split_scheme(args.split or config["split"])

    try:
        check_class_weight(cfg["class_weight"], SECTION)  # 读取数据前先检查配置
        table = sequence_split_table(project_path(config["data_root"]), scheme, cfg["seq_len"], cfg["val_fraction"])
        preprocessor = load_or_fit(config, scheme)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"错误：{e}") from None
    print(f"划分方案：{scheme.name}，快照 {len(table)} 个（其中只作输入的 {int((table['subset'] == HISTORY).sum())} 个）")

    split_dir = project_path(config["results_dir"]) / "cls" / scheme.name
    for name in args.model or cfg["models"]:
        train_sequence_classifier(name, table, preprocessor, cfg, config["classifier"]["accuracy_bin_width"],
                                  split_dir / name, device)
    print(pd.read_csv(write_summary(split_dir)).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
