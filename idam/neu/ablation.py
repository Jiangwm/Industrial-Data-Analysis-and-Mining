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
训练结束后重写所有运行结果齐全的组；对比表只汇总配置中的种子。用 --epochs 或 --seed 试跑会覆盖同名的运行结果；
一个组的运行除种子外设置不一致（如混入了 --epochs 试跑的结果）时报错，不生成该组的对比表。
"""

import argparse
from collections.abc import Sequence
from dataclasses import MISSING, asdict, dataclass, fields
import json
from pathlib import Path
from typing import ClassVar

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
from idam.neu.train_classifier import list_misclassified, make_datasets, make_loaders, use_amp
from idam.plotting import Panel, plot_curve_comparison
from idam.training import (
    FocalLoss, Logger, adamw, device_name, fit, make_deterministic, resolve_device, run_epoch, set_seed,
)

DEFAULT_CONFIG = "configs/neu.toml"

# runs.csv 的指标列；SUMMARY_METRICS 在 summary.csv 中给出种子间的均值与标准差
RUN_METRICS = (
    "accuracy", "macro_f1", "n_misclassified", "test_nll", "best_epoch", "best_val_acc", "epoch_to_threshold",
    "epoch_stable", "min_val_nll", "final_val_nll", "min_val_loss", "val_acc_tail_mean", "val_acc_tail_min",
    "sec_per_epoch", "train_seconds", "epochs",
)
SUMMARY_METRICS = (
    "accuracy", "macro_f1", "n_misclassified", "test_nll", "epoch_to_threshold", "epoch_stable", "best_epoch",
    "min_val_nll", "final_val_nll", "min_val_loss", "val_acc_tail_mean", "val_acc_tail_min", "sec_per_epoch",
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
MODEL_LABELS = {"resnet18": "ResNet-18"}  # 图标题中的模型名


# ---- 方案的学习率调度与损失函数 ----
# 配置中的 {"name": 名称, 参数...} 由 parse_schedule / parse_loss 解析成下面的规格：字段即可选参数，
# 有默认值的字段可省略；build 构造每个 epoch 末 step 一次的学习率调度，或损失函数。

@dataclass(frozen=True)
class FixedSpec:
    """固定学习率：保持 optimizer 的初始值，不需要调度器。"""

    name: ClassVar[str] = "fixed"

    def build(self, optimizer: torch.optim.Optimizer, epochs: int) -> LRScheduler | None:
        return None


@dataclass(frozen=True)
class StepSpec:
    """StepLR：每 step_size 个 epoch 乘以 gamma。"""

    name: ClassVar[str] = "step"
    step_size: int
    gamma: float = 0.1

    def build(self, optimizer: torch.optim.Optimizer, epochs: int) -> LRScheduler | None:
        return StepLR(optimizer, step_size=self.step_size, gamma=self.gamma)


@dataclass(frozen=True)
class WarmupCosineSpec:
    """前 warmup_epochs 个 epoch 用 LinearLR 从 start_factor × lr 线性升到 lr，之后 CosineAnnealingLR 以
    T_max = epochs − warmup_epochs 从 lr 余弦退火，两段用 SequentialLR 串起来。eta_min 是最后一个 epoch 结束时
    那次 step 之后的学习率，最后一个 epoch 训练时的学习率仍略高于它。warmup_epochs 须在 1 ~ epochs − 1 之间。
    """

    name: ClassVar[str] = "warmup_cosine"
    warmup_epochs: int
    start_factor: float = 0.1
    eta_min: float = 0.0

    def build(self, optimizer: torch.optim.Optimizer, epochs: int) -> LRScheduler | None:
        warmup = self.warmup_epochs
        if not 0 < warmup < epochs:
            raise ValueError(
                f"schedule warmup_cosine 的 warmup_epochs 应在 1 ~ {epochs - 1} 之间（共 {epochs} 个 epoch），实际为 {warmup}")
        return SequentialLR(
            optimizer,
            [LinearLR(optimizer, start_factor=self.start_factor, end_factor=1.0, total_iters=warmup),
             CosineAnnealingLR(optimizer, T_max=epochs - warmup, eta_min=self.eta_min)],
            milestones=[warmup],
        )


@dataclass(frozen=True)
class CrossEntropySpec:
    """nn.CrossEntropyLoss，label_smoothing 为 0 时即普通交叉熵。"""

    name: ClassVar[str] = "cross_entropy"
    label_smoothing: float = 0.0

    def build(self) -> nn.Module:
        return nn.CrossEntropyLoss(label_smoothing=self.label_smoothing)


@dataclass(frozen=True)
class FocalSpec:
    """idam.training.FocalLoss；alpha 为各缺陷类别的权重（按 CLASS_NAMES 的顺序），不给时不加权。"""

    name: ClassVar[str] = "focal"
    gamma: float = 2.0
    alpha: Sequence[float] | None = None

    def build(self) -> nn.Module:
        return FocalLoss(gamma=self.gamma, alpha=self.alpha)


ScheduleSpec = FixedSpec | StepSpec | WarmupCosineSpec
LossSpec = CrossEntropySpec | FocalSpec
# schedule.name、loss.name 的可选值 → 规格类；同时决定能写哪些参数和构造什么
SCHEDULES: dict[str, type[ScheduleSpec]] = {spec.name: spec for spec in (FixedSpec, StepSpec, WarmupCosineSpec)}
LOSSES: dict[str, type[LossSpec]] = {spec.name: spec for spec in (CrossEntropySpec, FocalSpec)}


def parse_spec(config: dict, where: str, specs: dict[str, type]):
    """{"name": 名称, 参数...} → specs[名称] 的实例，未给出的参数取默认值。

    名称不在 specs 中、参数不是该规格的字段或缺少无默认值的参数时报 ValueError；where 为报错信息中的位置。
    """
    params = dict(config)
    name = params.pop("name", None)
    if name not in specs:
        raise ValueError(f"{where}.name 应为 {'、'.join(specs)} 之一，实际为 {name!r}")
    spec_fields = {field.name: field for field in fields(specs[name])}
    unknown = sorted(set(params) - set(spec_fields))
    if unknown:
        raise ValueError(f"{where} {name} 不支持参数 {unknown}，可选 {sorted(spec_fields)}")
    missing = sorted(key for key, field in spec_fields.items() if field.default is MISSING and key not in params)
    if missing:
        raise ValueError(f"{where} {name} 缺少参数 {missing}")
    return specs[name](**params)


def parse_schedule(config: dict, where: str = "schedule") -> ScheduleSpec:
    """方案的 schedule 配置 → 学习率调度规格：fixed、step（StepLR）或 warmup_cosine（线性 warmup 后余弦退火）。"""
    return parse_spec(config, where, SCHEDULES)


def parse_loss(config: dict, where: str = "loss") -> LossSpec:
    """方案的 loss 配置 → 损失函数规格：cross_entropy（label_smoothing 默认 0）或 focal（gamma 默认 2，alpha 默认不加权）。"""
    return parse_spec(config, where, LOSSES)


def spec_to_dict(spec: ScheduleSpec | LossSpec) -> dict:
    """规格 → {"name": 名称, 参数...}，含取默认值的参数；写入 metrics.json 与 train.log。"""
    return {"name": spec.name, **asdict(spec)}


@dataclass(frozen=True)
class Variant:
    name: str
    label: str  # 对比表与曲线图中的名称
    schedule: ScheduleSpec
    loss: LossSpec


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
        names = list(dict.fromkeys(
            variant for group in (groups or self.groups) for variant in self.groups[group].variants))
        unknown = sorted(set(variants or ()) - set(names))
        if unknown:
            raise ValueError(f"方案 {unknown} 不在所选的组中，可选：{'、'.join(names)}")
        return [name for name in names if variants is None or name in variants]


def load_ablation(config: dict) -> Ablation:
    """读取配置的 [ablation] 节，解析每个方案的学习率调度与损失函数，检查每个组引用的方案。"""
    section = config["ablation"]
    variants = {}
    for name, spec in section["variants"].items():
        where = f"[ablation.variants.{name}]"
        variants[name] = Variant(name, spec.get("label", name), parse_schedule(spec["schedule"], f"{where} schedule"),
                                 parse_loss(spec["loss"], f"{where} loss"))
    groups = {}
    for name, spec in section["groups"].items():
        undefined = [variant for variant in spec["variants"] if variant not in variants]
        if undefined:
            raise ValueError(f"[ablation.groups.{name}] 引用了未定义的方案 {undefined}")
        groups[name] = Group(name, spec.get("label", name), tuple(spec["variants"]))
    return Ablation(section["model"], tuple(section["seeds"]), float(section["val_acc_threshold"]),
                    int(section["tail_epochs"]), groups, variants)


def check_schedules(ablation: Ablation, names: list[str], epochs: int) -> None:
    """在训练和读取数据之前，确认所选方案的学习率调度能在 epochs 个 epoch 内构造（如 warmup 比总 epoch 数短）。"""
    for name in names:
        dummy = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
        ablation.variants[name].schedule.build(dummy, epochs)


def convergence_stats(history: pd.DataFrame, threshold: float, tail_epochs: int) -> dict:
    """由 fit 的 history 计算收敛速度、验证损失、后期稳定性与用时：

    epoch_to_threshold                  验证准确率首次 ≥ threshold 的 epoch
    epoch_stable                        从该 epoch 起直到训练结束，验证准确率一直 ≥ threshold
    min_val_nll                         验证 NLL 的最小值
    final_val_nll                       最后一个 epoch 的验证 NLL
    min_val_loss                        验证损失（各方案自身的损失函数）的最小值，不同损失函数之间不可比
    val_acc_tail_mean、val_acc_tail_min 最后 tail_epochs 个 epoch 验证准确率的均值与最小值
    sec_per_epoch                       每 epoch 用时（训练 + 验证）的中位数，不受第 1 个 epoch cuDNN 预热的影响
    epochs                              训练的 epoch 数
    两个 epoch 指标在始终未达到时为 None。
    """
    epochs, acc = history["epoch"], history["val_acc"]
    reached, below = epochs[acc >= threshold], epochs[acc < threshold]
    if below.empty:
        stable = int(epochs.iloc[0])
    else:
        stable = int(below.iloc[-1]) + 1 if below.iloc[-1] < epochs.iloc[-1] else None
    tail = acc.tail(tail_epochs)
    return {
        "epoch_to_threshold": int(reached.iloc[0]) if len(reached) else None,
        "epoch_stable": stable,
        "min_val_nll": float(history["val_nll"].min()),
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
    amp = use_amp(cfg, device)

    loaders = make_loaders(datasets, cfg, device)
    model = build_classifier(ablation.model, len(CLASS_NAMES)).to(device)
    optimizer = adamw(model, cfg)
    criterion = variant.loss.build().to(device)
    scheduler = variant.schedule.build(optimizer, cfg["epochs"])
    best_state: dict[str, torch.Tensor] = {}

    def keep_best(epoch: int, val_acc: float, val_loss: float) -> None:
        best_state.update({k: v.detach().clone() for k, v in model.state_dict().items()})

    run_name = f"{variant.name}/seed{seed}"
    schedule, loss = spec_to_dict(variant.schedule), spec_to_dict(variant.loss)
    log(f"[{run_name}] {variant.label}：schedule {schedule}，loss {loss}；{ablation.model}，"
        f"设备 {device}（AMP={amp}），{cfg['epochs']} epochs")
    result = fit(run_name, model, loaders, criterion, optimizer, cfg["epochs"], device, log, keep_best,
                 scheduler=scheduler, amp=amp)
    history = result.history
    history.to_csv(out_dir / "history.csv", index=False)

    model.load_state_dict(best_state)
    test = run_epoch(model, loaders["test"], criterion, device, amp=amp)
    metrics = classification_metrics(test.labels, test.preds, CLASS_NAMES)
    misclassified = list_misclassified(datasets["test"].image_ids, test.labels, test.preds)
    metrics.update({
        "variant": variant.name,
        "label": variant.label,
        "seed": seed,
        "model": ablation.model,
        "schedule": schedule,
        "loss": loss,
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


def check_same_setup(group: Group, metrics: dict[tuple[str, int], dict]) -> None:
    """一个组的各次运行除随机种子外须用同样的设置：模型与 metrics.json 中记录的 [classifier] 超参数（含 epochs）。

    不一致时报 ValueError 并列出各设置对应的运行，例如用 --epochs 试跑的结果写进同一目录后，不会悄悄混进对比表。
    """
    runs_by_setup: dict[str, list[str]] = {}
    for (variant, seed), run_metrics in metrics.items():
        setup = {"model": run_metrics["model"], **{k: v for k, v in run_metrics["config"].items() if k != "seed"}}
        runs_by_setup.setdefault(json.dumps(setup, sort_keys=True), []).append(f"{variant}/seed{seed}")
    if len(runs_by_setup) > 1:
        details = "\n".join(f"  {setup}：{'、'.join(runs)}" for setup, runs in runs_by_setup.items())
        raise ValueError(f"{group.label}组（{group.name}）各次运行的设置除随机种子外不一致，未生成对比表；"
                         f"请用相同的设置重跑这些运行：\n{details}")


def summarize_group(group: Group, ablation: Ablation, root: Path) -> pd.DataFrame | None:
    """汇总一个组在配置中全部种子上的结果，写出 <root>/<组>/runs.csv、summary.csv、curves.png。

    有运行结果缺失时不写任何文件，返回 None；各次运行除种子外的设置不一致时报 ValueError（见 check_same_setup）。
    """
    runs = [(variant, seed) for variant in group.variants for seed in ablation.seeds]
    if not all((run_dir(root, variant, seed) / "metrics.json").exists() for variant, seed in runs):
        return None
    metrics = {
        (variant, seed): json.loads((run_dir(root, variant, seed) / "metrics.json").read_text(encoding="utf-8"))
        for variant, seed in runs
    }
    check_same_setup(group, metrics)
    rows = [
        {"variant": variant, "label": ablation.variants[variant].label, "seed": seed,
         **{k: run_metrics[k] for k in RUN_METRICS}}
        for (variant, seed), run_metrics in metrics.items()
    ]
    table = pd.DataFrame(rows)
    table[list(RUN_METRICS)] = table[list(RUN_METRICS)].apply(pd.to_numeric)  # epoch_to_threshold 的 None → NaN

    grouped = table.groupby("variant", sort=False)[list(SUMMARY_METRICS)]
    complete = grouped.count().eq(grouped.size(), axis=0)  # 有种子未达到阈值时，均值记为 NaN 而不是只平均达到的种子
    mean, std = grouped.mean().where(complete), grouped.std().where(complete)
    summary = pd.DataFrame({"label": [ablation.variants[variant].label for variant in mean.index],
                            "n_seeds": grouped.size()}, index=mean.index)
    for col in SUMMARY_METRICS:
        summary[f"{col}_mean"], summary[f"{col}_std"] = mean[col], std[col]

    out_dir = root / group.name
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "runs.csv", index=False)
    summary = summary.reset_index()
    summary.to_csv(out_dir / "summary.csv", index=False)

    histories = {
        ablation.variants[variant].label: [pd.read_csv(run_dir(root, variant, seed) / "history.csv")
                                           for seed in ablation.seeds]
        for variant in group.variants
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
        out[title] = [f"{mean:.{digits}f} ± {std:.{digits}f}"
                      for mean, std in zip(summary[f"{col}_mean"], summary[f"{col}_std"])]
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
        try:
            summary = summarize_group(group, ablation, root)
        except ValueError as e:
            raise SystemExit(f"错误：{e}") from None
        if summary is None:
            print(f"{group.label}组（{group.name}）在种子 {list(ablation.seeds)} 上的运行结果不全，未生成对比表")
            continue
        print(f"\n{group.label}组（{len(ablation.seeds)} 个种子，均值 ± 标准差），已写入 {root / group.name}")
        print(format_summary(summary).to_string(index=False))


if __name__ == "__main__":
    main()
