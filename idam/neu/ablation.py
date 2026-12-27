"""ResNet-18 学习率调度与损失函数对照实验（工单 #10）。

用法（在项目根目录）：
    conda run -n agents python -m idam.neu.ablation                            # 两组的全部方案 × 配置中的全部种子
    conda run -n agents python -m idam.neu.ablation --group lr                 # 只跑学习率调度组
    conda run -n agents python -m idam.neu.ablation --variant focal --seed 42  # 只跑一个方案的一个种子
    conda run -n agents python -m idam.neu.ablation --summary-only             # 不训练，由已有结果重新生成对比表和曲线

方案与分组在 configs/neu.toml 的 [ablation]。每个方案只规定学习率调度和损失函数，其余超参数取 [classifier]，
与 train_classifier 的基线相同；两组共用的基线方案每个种子只训练一次。每次运行按验证准确率选最优 epoch
（同分取验证损失更低者，与基线相同），用该 epoch 的权重在测试集上评估一次，权重只留在内存中、不写盘。
基线的测试准确率已经是 1.000，所以除 Accuracy、Macro-F1 外还记录收敛速度、验证交叉熵（NLL，各方案按同一口径
计算，不受 label smoothing 与 Focal Loss 改变损失尺度的影响）、后期稳定性与每 epoch 用时。

输出到 <results_dir>/ablation/：
    runs/<方案>/seed<种子>/   history.csv、metrics.json、train.log（每次运行）
    <组>/runs.csv             每个方案每个种子一行
    <组>/summary.csv          每个方案一行，各指标在种子间的均值（_mean）与样本标准差（_std）
    <组>/curves.png           各方案训练 / 验证曲线叠加，实线为种子均值，阴影为最小值~最大值
训练结束后重写所有运行结果齐全的组；对比表只汇总配置中的种子。用 --epochs 或 --seed 试跑会覆盖同名的运行结果。
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, LRScheduler, SequentialLR, StepLR

from idam.config import load_config, project_path
from idam.evaluation import classification_metrics
from idam.neu.export_split import split_from_config
from idam.neu.metadata import CLASS_NAMES
from idam.neu.models import build_classifier
from idam.neu.train_classifier import make_datasets, make_loaders
from idam.plotting import Panel, plot_curve_comparison
from idam.training import (
    FocalLoss, Logger, device_name, fit, make_deterministic, resolve_device, run_epoch, set_seed,
)

DEFAULT_CONFIG = "configs/neu.toml"
_REQUIRED = object()
# 各学习率调度与损失函数的参数及默认值；_REQUIRED 表示必须在配置中给出
_SCHEDULE_PARAMS = {
    "fixed": {},
    "step": {"step_size": _REQUIRED, "gamma": 0.1},
    "warmup_cosine": {"warmup_epochs": _REQUIRED, "start_factor": 0.1, "eta_min": 0.0},
}
_LOSS_PARAMS = {
    "cross_entropy": {"label_smoothing": 0.0},
    "focal": {"gamma": 2.0, "alpha": None},
}

# runs.csv 的指标列；SUMMARY_METRICS 在 summary.csv 中给出种子间的均值与标准差
RUN_METRICS = (
    "accuracy", "macro_f1", "n_misclassified", "test_nll", "best_epoch", "best_val_acc", "epoch_to_threshold",
    "epoch_stable", "epoch_to_perfect", "min_val_nll", "min_val_nll_epoch", "final_val_nll", "min_val_loss",
    "val_acc_tail_mean", "val_acc_tail_min", "sec_per_epoch", "train_seconds", "epochs",
)
SUMMARY_METRICS = (
    "accuracy", "macro_f1", "n_misclassified", "test_nll", "epoch_to_threshold", "epoch_stable", "epoch_to_perfect",
    "best_epoch", "min_val_nll", "final_val_nll", "min_val_loss", "val_acc_tail_mean", "val_acc_tail_min",
    "sec_per_epoch",
)
PANELS = (
    Panel("train_loss", "训练损失（各自的损失函数）", log=True),
    Panel("val_loss", "验证损失（各自的损失函数）", log=True),
    Panel("val_nll", "验证交叉熵 NLL（同一口径）", log=True),
    # 准确率很快接近 1，纵轴从 0.95 起才看得出方案间的差别；更低的点（如第 1 个 epoch）在图外
    Panel("train_acc", "训练准确率（纵轴从 0.95 起）", ylim=(0.95, 1.002)),
    Panel("val_acc", "验证准确率（纵轴从 0.95 起）", ylim=(0.95, 1.002)),
    Panel("lr", "学习率", log=True),
)
MODEL_LABELS = {"resnet18": "ResNet-18", "efficientnet_b0": "EfficientNet-B0"}  # 图标题中的模型名


def _parse(spec: dict, kind: str, allowed: dict[str, dict]) -> tuple[str, dict]:
    """{"name": 名称, 参数...} → (名称, 补上默认值的参数)。名称、参数名不在 allowed 中或缺少必填参数时报 ValueError。"""
    params = dict(spec)
    name = params.pop("name", None)
    if name not in allowed:
        raise ValueError(f"{kind}.name 应为 {'、'.join(allowed)} 之一，实际为 {name!r}")
    unknown = sorted(set(params) - set(allowed[name]))
    if unknown:
        raise ValueError(f"{kind} {name} 不支持参数 {unknown}，可选 {sorted(allowed[name])}")
    params = {**allowed[name], **params}
    missing = sorted(k for k, v in params.items() if v is _REQUIRED)
    if missing:
        raise ValueError(f"{kind} {name} 缺少参数 {missing}")
    return name, params


def build_loss(spec: dict) -> nn.Module:
    """方案的 loss 配置 → 损失函数：cross_entropy（label_smoothing 默认 0）或 focal（gamma 默认 2，alpha 默认不加权）。"""
    name, params = _parse(spec, "loss", _LOSS_PARAMS)
    if name == "cross_entropy":
        return nn.CrossEntropyLoss(label_smoothing=params["label_smoothing"])
    return FocalLoss(gamma=params["gamma"], alpha=params["alpha"])


def build_scheduler(spec: dict, optimizer: torch.optim.Optimizer, epochs: int) -> LRScheduler | None:
    """方案的 schedule 配置 → 每个 epoch 末 step 一次的学习率调度。

    fixed：返回 None，学习率保持 optimizer 的初始值。
    step：StepLR，每 step_size 个 epoch 乘以 gamma。
    warmup_cosine：前 warmup_epochs 个 epoch 用 LinearLR 从 start_factor × lr 线性升到 lr，
        之后 CosineAnnealingLR 在剩下的 epochs − warmup_epochs 个 epoch 内从 lr 余弦退火到 eta_min，用 SequentialLR 串起来。
    """
    name, params = _parse(spec, "schedule", _SCHEDULE_PARAMS)
    if name == "fixed":
        return None
    if name == "step":
        return StepLR(optimizer, step_size=params["step_size"], gamma=params["gamma"])
    warmup = params["warmup_epochs"]
    if not 0 < warmup < epochs:
        raise ValueError(
            f"schedule warmup_cosine 的 warmup_epochs 应在 1 ~ {epochs - 1} 之间（共 {epochs} 个 epoch），实际为 {warmup}")
    return SequentialLR(
        optimizer,
        [LinearLR(optimizer, start_factor=params["start_factor"], end_factor=1.0, total_iters=warmup),
         CosineAnnealingLR(optimizer, T_max=epochs - warmup, eta_min=params["eta_min"])],
        milestones=[warmup],
    )


@dataclass(frozen=True)
class Variant:
    name: str
    label: str  # 对比表与曲线图中的名称
    schedule: dict
    loss: dict


@dataclass(frozen=True)
class Group:
    name: str
    label: str
    variants: tuple[str, ...]


@dataclass(frozen=True)
class Ablation:
    model: str
    seeds: tuple[int, ...]
    val_acc_threshold: float
    tail_epochs: int
    groups: dict[str, Group]
    variants: dict[str, Variant]

    def select(self, groups: list[str] | None = None, variants: list[str] | None = None) -> list[str]:
        """要训练的方案：所选组（默认全部）中的方案按配置顺序去重，再只保留 variants（默认全部）。名称不存在时报 ValueError。"""
        unknown = sorted(set(groups or ()) - set(self.groups))
        if unknown:
            raise ValueError(f"未知的组 {unknown}，可选：{'、'.join(self.groups)}")
        names = list(dict.fromkeys(v for g in (groups or self.groups) for v in self.groups[g].variants))
        unknown = sorted(set(variants or ()) - set(names))
        if unknown:
            raise ValueError(f"方案 {unknown} 不在所选的组中，可选：{'、'.join(names)}")
        return [v for v in names if variants is None or v in variants]


def load_ablation(config: dict) -> Ablation:
    """读取配置的 [ablation] 节，检查每个方案的学习率调度与损失函数、每个组引用的方案。"""
    section = config["ablation"]
    variants = {}
    for name, spec in section["variants"].items():
        _parse(spec["schedule"], f"[ablation.variants.{name}] schedule", _SCHEDULE_PARAMS)
        _parse(spec["loss"], f"[ablation.variants.{name}] loss", _LOSS_PARAMS)
        variants[name] = Variant(name, spec.get("label", name), dict(spec["schedule"]), dict(spec["loss"]))
    groups = {}
    for name, spec in section["groups"].items():
        undefined = [v for v in spec["variants"] if v not in variants]
        if undefined:
            raise ValueError(f"[ablation.groups.{name}] 引用了未定义的方案 {undefined}")
        groups[name] = Group(name, spec.get("label", name), tuple(spec["variants"]))
    return Ablation(section["model"], tuple(section["seeds"]), float(section["val_acc_threshold"]),
                    int(section["tail_epochs"]), groups, variants)


def check_schedules(ablation: Ablation, names: list[str], epochs: int) -> None:
    """在训练和读取数据之前，确认所选方案的学习率调度能在 epochs 个 epoch 内构造（如 warmup 比总 epoch 数短）。"""
    for name in names:
        dummy = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
        build_scheduler(ablation.variants[name].schedule, dummy, epochs)


def convergence_stats(history: pd.DataFrame, threshold: float, tail_epochs: int) -> dict:
    """由 fit 的 history 计算收敛速度、验证损失、后期稳定性与用时：

    epoch_to_threshold                  验证准确率首次 ≥ threshold 的 epoch
    epoch_stable                        从该 epoch 起直到训练结束，验证准确率一直 ≥ threshold
    epoch_to_perfect                    验证准确率首次为 1（验证集全部分对）的 epoch
    min_val_nll、min_val_nll_epoch      验证 NLL 的最小值及所在 epoch
    final_val_nll                       最后一个 epoch 的验证 NLL
    min_val_loss                        验证损失（各方案自身的损失函数）的最小值，不同损失函数之间不可比
    val_acc_tail_mean、val_acc_tail_min 最后 tail_epochs 个 epoch 验证准确率的均值与最小值
    sec_per_epoch                       每 epoch 用时（训练 + 验证）的中位数，不受第 1 个 epoch cuDNN 预热的影响
    epochs                              训练的 epoch 数
    三个 epoch 指标在始终未达到时为 None。
    """
    epochs, acc = history["epoch"], history["val_acc"]
    reached, below, perfect = epochs[acc >= threshold], epochs[acc < threshold], epochs[acc >= 1.0]
    if below.empty:
        stable = int(epochs.iloc[0])
    else:
        stable = int(below.iloc[-1]) + 1 if below.iloc[-1] < epochs.iloc[-1] else None
    best_nll = history["val_nll"].idxmin()
    tail = acc.tail(tail_epochs)
    return {
        "epoch_to_threshold": int(reached.iloc[0]) if len(reached) else None,
        "epoch_stable": stable,
        "epoch_to_perfect": int(perfect.iloc[0]) if len(perfect) else None,
        "min_val_nll": float(history.loc[best_nll, "val_nll"]),
        "min_val_nll_epoch": int(history.loc[best_nll, "epoch"]),
        "final_val_nll": float(history["val_nll"].iloc[-1]),
        "min_val_loss": float(history["val_loss"].min()),
        "val_acc_tail_mean": float(tail.mean()),
        "val_acc_tail_min": float(tail.min()),
        "sec_per_epoch": float(history["seconds"].median()),
        "epochs": len(history),
    }


def train_run(
    variant: Variant, seed: int, datasets: dict, cfg: dict, ablation: Ablation, out_dir: Path, device: torch.device
) -> dict:
    """用一个随机种子训练一个方案，写出 history.csv、metrics.json、train.log，返回 metrics。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(out_dir / "train.log")
    cfg = {**cfg, "seed": seed}
    set_seed(seed)
    amp = bool(cfg["amp"]) and device.type == "cuda"

    loaders = make_loaders(datasets, cfg, device)
    model = build_classifier(ablation.model, len(CLASS_NAMES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    criterion = build_loss(variant.loss).to(device)
    scheduler = build_scheduler(variant.schedule, optimizer, cfg["epochs"])
    best_state: dict[str, torch.Tensor] = {}

    def keep_best(epoch: int, val_acc: float, val_loss: float) -> None:
        best_state.update({k: v.detach().clone() for k, v in model.state_dict().items()})

    run_name = f"{variant.name}/seed{seed}"
    log(f"[{run_name}] {variant.label}：schedule {variant.schedule}，loss {variant.loss}；{ablation.model}，"
        f"设备 {device}（AMP={amp}），{cfg['epochs']} epochs")
    result = fit(run_name, model, loaders, criterion, optimizer, cfg["epochs"], device, log, keep_best,
                 scheduler=scheduler, amp=amp)
    history = result.history
    history.to_csv(out_dir / "history.csv", index=False)

    model.load_state_dict(best_state)
    test = run_epoch(model, loaders["test"], criterion, device, amp=amp)
    metrics = classification_metrics(test.labels, test.preds, CLASS_NAMES)
    misclassified = [
        {"image_id": image_id, "true": CLASS_NAMES[t], "pred": CLASS_NAMES[p]}
        for image_id, t, p in zip(datasets["test"].image_ids, test.labels, test.preds) if t != p
    ]
    metrics.update({
        "variant": variant.name,
        "label": variant.label,
        "seed": seed,
        "model": ablation.model,
        "schedule": variant.schedule,
        "loss": variant.loss,
        "test_nll": test.nll,
        "test_loss": test.loss,
        "n_misclassified": len(misclassified),
        "misclassified": misclassified,
        "best_epoch": result.best_epoch,
        "best_val_acc": result.best_val_acc,
        "best_val_loss": result.best_val_loss,
        **convergence_stats(history, ablation.val_acc_threshold, ablation.tail_epochs),
        "train_seconds": float(history["seconds"].sum()),
        "device": str(device),
        "device_name": device_name(device),
        "config": cfg,
    })
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[{run_name}] 最优 epoch {result.best_epoch}：测试集 Accuracy {metrics['accuracy']:.4f}，"
        f"Macro-F1 {metrics['macro_f1']:.4f}，NLL {test.nll:.5f}；验证准确率首次 ≥ {ablation.val_acc_threshold} 在第 "
        f"{metrics['epoch_to_threshold']} 个 epoch、从第 {metrics['epoch_stable']} 个 epoch 起保持，"
        f"最低验证 NLL {metrics['min_val_nll']:.5f}，共 {metrics['train_seconds']:.0f} s")
    log.close()
    return metrics


def run_dir(root: Path, variant: str, seed: int) -> Path:
    return root / "runs" / variant / f"seed{seed}"


def summarize_group(group: Group, ablation: Ablation, root: Path) -> pd.DataFrame | None:
    """汇总一个组在配置中全部种子上的结果，写出 <root>/<组>/runs.csv、summary.csv、curves.png。

    有运行结果缺失时不写任何文件，返回 None。
    """
    runs = [(v, s) for v in group.variants for s in ablation.seeds]
    if not all((run_dir(root, v, s) / "metrics.json").exists() for v, s in runs):
        return None
    rows = []
    for v, s in runs:
        m = json.loads((run_dir(root, v, s) / "metrics.json").read_text(encoding="utf-8"))
        rows.append({"variant": v, "label": ablation.variants[v].label, "seed": s, **{k: m[k] for k in RUN_METRICS}})
    table = pd.DataFrame(rows)
    table[list(RUN_METRICS)] = table[list(RUN_METRICS)].apply(pd.to_numeric)  # epoch_to_threshold 的 None → NaN

    grouped = table.groupby("variant", sort=False)[list(SUMMARY_METRICS)]
    complete = grouped.count().eq(grouped.size(), axis=0)  # 有种子未达到阈值时，均值记为 NaN 而不是只平均达到的种子
    mean, std = grouped.mean().where(complete), grouped.std().where(complete)
    summary = pd.DataFrame({"label": [ablation.variants[v].label for v in mean.index],
                            "n_seeds": grouped.size()}, index=mean.index)
    for col in SUMMARY_METRICS:
        summary[f"{col}_mean"], summary[f"{col}_std"] = mean[col], std[col]

    out_dir = root / group.name
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "runs.csv", index=False)
    summary = summary.reset_index()
    summary.to_csv(out_dir / "summary.csv", index=False)

    histories = {
        ablation.variants[v].label: [pd.read_csv(run_dir(root, v, s) / "history.csv") for s in ablation.seeds]
        for v in group.variants
    }
    fig = plot_curve_comparison(
        histories, PANELS,
        f"{MODEL_LABELS.get(ablation.model, ablation.model)} {group.label}对照"
        f"（{len(ablation.seeds)} 个种子的均值，阴影为最小值~最大值）",
    )
    fig.savefig(out_dir / "curves.png", dpi=150)
    plt.close(fig)
    return summary


def format_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """summary.csv → 控制台显示用的“均值 ± 标准差”表。"""
    columns = {
        "accuracy": ("Accuracy", 4), "macro_f1": ("Macro-F1", 4), "test_nll": ("测试 NLL", 5),
        "epoch_to_threshold": ("首次达阈值 epoch", 1), "epoch_stable": ("稳定达阈值 epoch", 1),
        "best_epoch": ("最优 epoch", 1),
        "min_val_nll": ("最低验证 NLL", 5), "final_val_nll": ("末 epoch 验证 NLL", 5),
        "val_acc_tail_min": ("后期验证准确率最小值", 4), "sec_per_epoch": ("每 epoch 用时 s", 2),
    }
    out = pd.DataFrame({"方案": summary["label"]})
    for col, (title, digits) in columns.items():
        out[title] = [f"{m:.{digits}f} ± {s:.{digits}f}" for m, s in zip(summary[f"{col}_mean"], summary[f"{col}_std"])]
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="ResNet-18 学习率调度与损失函数对照实验")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"配置文件（默认 {DEFAULT_CONFIG}）")
    parser.add_argument("--group", action="append", help="只跑这些组，可重复；默认 [ablation.groups] 中的全部组")
    parser.add_argument("--variant", action="append", help="只跑这些方案，可重复；默认所选组的全部方案")
    parser.add_argument("--seed", type=int, action="append", help="只跑这些种子，可重复；默认取配置。对比表总是汇总配置中的种子")
    parser.add_argument("--epochs", type=int, help="覆盖 [classifier] epochs，用于快速试跑")
    parser.add_argument("--device", default="cuda", help="训练设备，默认 cuda；没有 GPU 时须显式指定 --device cpu")
    parser.add_argument("--summary-only", action="store_true", help="不训练，只由已有结果重新生成各组的对比表与曲线")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    cfg = {k: v for k, v in config["classifier"].items() if k != "models"}
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    try:
        ablation = load_ablation(config)
        selected = ablation.select(args.group, args.variant)
        check_schedules(ablation, selected, cfg["epochs"])
    except ValueError as e:
        raise SystemExit(f"错误：{e}") from None
    root = project_path(config["results_dir"]) / "ablation"

    if not args.summary_only:
        device = resolve_device(args.device)
        try:
            split = split_from_config(config)
        except (FileNotFoundError, ValueError) as e:
            raise SystemExit(f"错误：{e}") from None
        datasets = make_datasets(split)
        make_deterministic()
        # 种子在外层：GPU 温度等随时间的变化对各方案的用时影响相近
        for seed in args.seed or ablation.seeds:
            for name in selected:
                train_run(ablation.variants[name], seed, datasets, cfg, ablation, run_dir(root, name, seed), device)

    for group in ablation.groups.values():
        summary = summarize_group(group, ablation, root)
        if summary is None:
            print(f"{group.label}组（{group.name}）在种子 {list(ablation.seeds)} 上的运行结果不全，未生成对比表")
            continue
        print(f"\n{group.label}组（{len(ablation.seeds)} 个种子，均值 ± 标准差），已写入 {root / group.name}")
        print(format_summary(summary).to_string(index=False))


if __name__ == "__main__":
    main()
