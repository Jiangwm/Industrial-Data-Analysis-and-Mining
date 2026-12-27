"""在连续快照的特征序列上训练 LSTM 剩余寿命回归（GPU），训练窗口、按轴承留一与评估区间同随机森林 / GBR（ADR-0002）。

用法（在项目根目录）：
    conda run -n agents python -m idam.bearing.train_rul_lstm
    conda run -n agents python -m idam.bearing.train_rul_lstm --split fixed_bearing
    conda run -n agents python -m idam.bearing.train_rul_lstm --epochs 10      # 快速试跑

序列终点与 idam.bearing.train_rul 的快照相同：训练终点为训练轴承在 [rul] train_progress 内的快照（每个轴承最多
200 个），测试终点为测试轴承在 [rul] eval_intervals 覆盖范围（默认 55%~100%）内的全部快照，标签为终点的归一化
剩余寿命。每个终点的输入为同一轴承以它结尾的 seq_len 个连续快照（idam.bearing.sequence）。折的划分同 train_rul
（plan_folds：同轴承按时间划分时按轴承留一），每折在自己的训练终点上重新拟合特征预处理器，与 train_rul 的各折相同。
每折的训练：
1. 选 epoch 数（内层按轴承留一）：依次留出该折的一个训练轴承作验证，用其余训练轴承（预处理器也只在它们上拟合）
   训练一个 LSTM [rul.lstm] epochs 个 epoch，记录验证轴承上每个 epoch 的 MSE；取全部验证序列合并 MSE 最小的 epoch。
   测试轴承不参与这一步。
2. 用该折全部训练轴承训练 n_members 个随机种子不同的 LSTM，学习率轨迹与第 1 步相同，在选出的 epoch 处停止。
   点估计取各网络的平均，区间取 [rul] quantiles 分位数（interval_method = "seed_ensemble_quantiles"）。这些网络用
   相同的轴承训练，区间只反映随机种子带来的分歧，远窄于对新轴承的实际误差，不能当作剩余寿命的不确定范围。
输出到 <results_dir>/rul/<split>/lstm/：
    model.joblib 或 model_<轴承>.joblib
                       SequenceRulPredictor（含该折的预处理器、健康基线与全部网络），命名同 train_rul，
                       诊断某轴承时用 train_rul.predictor_path 找到没见过它的那一折
    metrics.json、predictions.csv、rul_curves.png
                       与随机森林 / GBR 格式相同；metrics.json 另有 n_padded（需补齐的序列数）与 interval_method
    history.csv、train.log、validation_curves.png
                       每个 epoch 的训练与验证损失、内层验证曲线
    history_check.csv  测试终点只用最近 10、5、3、1 个快照（其余补齐）时各评估区间的指标，训练中没有补齐的序列
最后重写 <results_dir>/rul/<split>/summary.csv，lstm 与随机森林 / GBR 并列。
"""

import argparse
from dataclasses import replace
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from idam.bearing.fit_preprocessor import new_preprocessor
from idam.bearing.preprocessing import FeaturePreprocessor, compute_health_baselines
from idam.bearing.rul import DEFAULT_QUANTILES, interval_label, rul_metrics
from idam.bearing.sequence import (
    SequenceRulPredictor, history_check_lengths, history_table, locate_snapshots, n_padded,
)
from idam.bearing.splits import SPLIT_SCHEMES, build_split_table, get_split_scheme
from idam.bearing.train_rul import (
    EVALUATION_ZH, ID_COLUMNS, Fold, fold_record, interval_lines, plan_folds, remove_stale_models, write_rul_results,
    write_summary,
)
from idam.config import load_config, project_path
from idam.plotting import use_chinese_font
from idam.training import Logger, adamw_cosine, device_name, make_deterministic, resolve_device, set_seed

DEFAULT_CONFIG = "configs/bearing.toml"
MODEL_NAME = "lstm"
INTERVAL_METHOD = "seed_ensemble_quantiles"  # 区间为随机种子不同的网络预测的分位数


class _SequenceData:
    """一组轴承的连续快照特征表 history 与其中的序列终点 ends（ends 的快照都在 history 中）。"""

    def __init__(self, history: pd.DataFrame, ends: pd.DataFrame, bearings):
        self.history = history[history["bearing_id"].isin(bearings)]
        self.ends = ends[ends["bearing_id"].isin(bearings)]
        self.labels = locate_snapshots(self.history, self.ends)

    @property
    def features(self) -> pd.DataFrame:
        """终点快照的特征表，用于拟合预处理器。"""
        return self.history.loc[self.labels]

    def tensors(self, predictor: SequenceRulPredictor) -> tuple[torch.Tensor, torch.Tensor]:
        x = predictor.inputs(self.history, ends=self.labels)
        return torch.from_numpy(x), torch.tensor(self.ends["rul_norm"].to_numpy(), dtype=torch.float32)

    def predict(self, predictor: SequenceRulPredictor, max_history: int | None = None) -> pd.DataFrame:
        """各终点的预测（行索引同 ends），不含 n_history 列。"""
        pred = predictor.predict(self.history, ends=self.labels, max_history=max_history).drop(columns="n_history")
        pred.index = self.ends.index
        return pred


def _new_predictor(preprocessor: FeaturePreprocessor, cfg: dict, quantiles) -> SequenceRulPredictor:
    return SequenceRulPredictor(MODEL_NAME, preprocessor, cfg["seq_len"], cfg["hidden_size"], cfg["num_layers"],
                                cfg["dropout"], quantiles)


def fit_network(
    network: nn.Module, train: tuple[torch.Tensor, torch.Tensor], val: tuple[torch.Tensor, torch.Tensor] | None,
    cfg: dict, n_epochs: int, seed: int, device: torch.device,
) -> pd.DataFrame:
    """以 MSE 训练一个网络 n_epochs 个 epoch，返回每个 epoch 一行：epoch、train_loss、val_loss（无验证集时为 NaN）、
    lr、seconds。AdamW 的学习率按 cfg["epochs"] 余弦退火，n_epochs 更小时中途停止，与内层验证时的轨迹相同。"""
    optimizer, scheduler = adamw_cosine(network, cfg)
    criterion = nn.MSELoss()
    loader = DataLoader(TensorDataset(*train), batch_size=cfg["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    x_val, y_val = (None, None) if val is None else (val[0].to(device), val[1].to(device))
    rows = []
    for epoch in range(1, n_epochs + 1):
        start = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        network.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = criterion(network(xb)[:, 0], yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(yb)
        val_loss = float("nan")
        if x_val is not None:
            network.eval()
            with torch.no_grad():
                val_loss = criterion(network(x_val)[:, 0], y_val).item()
        scheduler.step()
        rows.append({"epoch": epoch, "train_loss": total / len(train[1]), "val_loss": val_loss, "lr": lr,
                     "seconds": time.perf_counter() - start})
    return pd.DataFrame(rows)


def select_epochs(
    fold: Fold, train_ends: pd.DataFrame, history: pd.DataFrame, baselines: pd.DataFrame, settings: dict,
    cfg: dict, quantiles, device: torch.device,
) -> tuple[int, pd.DataFrame]:
    """内层按轴承留一选 epoch 数，返回 (epoch 数, 各验证轴承每个 epoch 的验证 MSE 与序列数)。

    依次留出 fold 的一个训练轴承作验证，预处理器和网络只用其余训练轴承；取全部验证序列合并 MSE 最小的 epoch。
    训练轴承只有 1 个时无法留一，返回 cfg["epochs"] 与空表。
    """
    if len(fold.train_bearings) < 2:
        return cfg["epochs"], pd.DataFrame()
    curves = []
    for val_bearing in fold.train_bearings:
        rest = [b for b in fold.train_bearings if b != val_bearing]
        inner_train, inner_val = _SequenceData(history, train_ends, rest), _SequenceData(history, train_ends, [val_bearing])
        predictor = _new_predictor(new_preprocessor(settings, baselines).fit(inner_train.features), cfg, quantiles).to(device)
        set_seed(cfg["seed"])
        network = predictor.add_network()
        curve = fit_network(network, inner_train.tensors(predictor), inner_val.tensors(predictor), cfg, cfg["epochs"],
                            cfg["seed"], device)
        curves.append(curve.assign(validation_bearing=val_bearing, n_val=len(inner_val.ends)))
    curves = pd.concat(curves, ignore_index=True)
    pooled = curves.assign(sse=curves["val_loss"] * curves["n_val"]).groupby("epoch")[["sse", "n_val"]].sum()
    best = int((pooled["sse"] / pooled["n_val"]).idxmin())
    return best, curves


def plot_validation_curves(curves: pd.DataFrame, selected: dict[str, int], title: str) -> Figure:
    """每折一条内层合并验证 RMSE（归一化剩余寿命）随 epoch 的曲线，圆点为选出的 epoch。"""
    use_chinese_font()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for fold_name, rows in curves.groupby("fold", sort=False):
        pooled = rows.assign(sse=rows["val_loss"] * rows["n_val"]).groupby("epoch")[["sse", "n_val"]].sum()
        rmse = np.sqrt(pooled["sse"] / pooled["n_val"])
        (line,) = ax.plot(rmse.index, rmse.to_numpy(), lw=1.5, label=f"留出 {fold_name}")
        best = selected[fold_name]
        ax.plot(best, rmse.loc[best], "o", color=line.get_color())
    ax.set(title=title, xlabel="epoch", ylabel="内层验证 RMSE（归一化剩余寿命）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def history_check(checks: pd.DataFrame, intervals) -> pd.DataFrame:
    """checks 为各 max_history 下测试终点的预测（ID_COLUMNS、预测列与 max_history），返回每个 max_history、
    每个评估区间一行的指标（同 summary.csv）。"""
    rows = []
    for k, part in checks.groupby("max_history", sort=False):
        for label, m in rul_metrics(part, intervals).items():
            rows.append({"max_history": k, "interval": label} | {c: v for c, v in m.items() if c != "per_bearing"})
    return pd.DataFrame(rows)


def train_lstm(
    folds: list[Fold], ends: pd.DataFrame, history: pd.DataFrame, baselines: pd.DataFrame, settings: dict,
    rul_cfg: dict, out_dir: Path, device: torch.device,
) -> dict:
    """按各折训练 LSTM 集成并写出全部结果。ends 为 build_split_table(with_features=False) 的训练、测试终点，
    history 为覆盖全部终点序列的连续快照特征表（history_table），out_dir 为 <results_dir>/rul/<划分方案>/lstm。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(out_dir / "train.log")
    make_deterministic()
    cfg = rul_cfg[MODEL_NAME]
    intervals = rul_cfg["eval_intervals"]
    quantiles = rul_cfg.get("quantiles", DEFAULT_QUANTILES)
    train_all, test_all = ends[ends["subset"] == "train"], ends[ends["subset"] == "test"]
    leave_one_out = any(fold.held_out for fold in folds)
    # 序列不跨轴承，一个终点是否需要补齐与它在哪一折无关
    padded = {s: n_padded(history, locate_snapshots(history, rows), cfg["seq_len"])
              for s, rows in (("train", train_all), ("test", test_all))}
    log(f"[{MODEL_NAME}] 设备 {device}，{len(folds)} 折，每折内层留一验证 {cfg['epochs']} epochs，"
        f"再训练 {cfg['n_members']} 个随机种子不同的网络；序列 {cfg['seq_len']} 个快照，"
        f"需补齐的终点 train/test = {padded['train']}/{padded['test']}")

    parts, checks, fold_info, histories, inner_curves, selected = [], [], [], [], [], {}
    start = time.perf_counter()
    for fold in folds:
        fold_name = fold.held_out or "all"
        train = _SequenceData(history, train_all, fold.train_bearings)
        test = _SequenceData(history, test_all, fold.test_bearings)
        preprocessor = new_preprocessor(settings, baselines).fit(train.features)

        fold_start = time.perf_counter()
        n_epochs, curves = select_epochs(fold, train_all, history, baselines, settings, cfg, quantiles, device)
        selected[fold_name] = n_epochs
        if not curves.empty:
            inner_curves.append(curves.assign(fold=fold_name))
            histories.append(curves.drop(columns="n_val").assign(fold=fold_name, stage="inner"))

        predictor = _new_predictor(preprocessor, cfg, quantiles).to(device)
        train_xy = train.tensors(predictor)
        for k in range(cfg["n_members"]):
            set_seed(cfg["seed"] + k)
            network = predictor.add_network()
            curve = fit_network(network, train_xy, None, cfg, n_epochs, cfg["seed"] + k, device)
            histories.append(curve.assign(fold=fold_name, stage="member", member=k))
        seconds = time.perf_counter() - fold_start
        predictor.info = {"split": out_dir.parent.name, "held_out": fold.held_out, "epochs": n_epochs}
        predictor.save(out_dir / fold.model_file)

        parts.append(pd.concat([test.ends[ID_COLUMNS], test.predict(predictor)], axis=1))
        for k in history_check_lengths(cfg["seq_len"]):
            pred = test.predict(predictor, max_history=k)
            checks.append(pd.concat([test.ends[ID_COLUMNS], pred], axis=1).assign(max_history=k))
        info = fold_record(fold, train.ends, train.predict(predictor)["rul_norm_pred"], preprocessor)
        info |= {"epochs": n_epochs, "train_seconds": seconds}
        if not curves.empty:
            at_best = curves[curves["epoch"] == n_epochs].set_index("validation_bearing")
            info["validation_bearings"] = at_best.index.tolist()
            info["inner_val_rmse_norm"] = {b: float(np.sqrt(v)) for b, v in at_best["val_loss"].items()}
            info["inner_val_rmse_norm_pooled"] = float(np.sqrt((at_best["val_loss"] * at_best["n_val"]).sum()
                                                               / at_best["n_val"].sum()))
        fold_info.append(info)
        log(f"[{MODEL_NAME}] 留出 {fold_name}：训练 {len(fold.train_bearings)} 个轴承 {len(train.ends)} 个序列，"
            f"选出 {n_epochs} epochs，{seconds:.1f} s；测试 {len(test.ends)} 个序列")
    total_seconds = time.perf_counter() - start
    remove_stale_models(out_dir, keep={fold.model_file for fold in folds})
    pd.concat(histories, ignore_index=True).to_csv(out_dir / "history.csv", index=False)

    predictions = pd.concat(parts)
    extra = {
        "n_members": cfg["n_members"],
        "interval_method": INTERVAL_METHOD,
        "n_padded": padded,
        "train_seconds": total_seconds,
        "device": str(device),
        "device_name": device_name(device),
    }
    metrics = write_rul_results(MODEL_NAME, predictions, fold_info, leave_one_out, rul_cfg, cfg, out_dir, extra)
    if inner_curves:
        fig = plot_validation_curves(pd.concat(inner_curves), selected, f"{MODEL_NAME} 内层按轴承留一的验证曲线")
        fig.savefig(out_dir / "validation_curves.png", dpi=150)
        plt.close(fig)
    checked = history_check(pd.concat(checks), intervals)
    checked.to_csv(out_dir / "history_check.csv", index=False)

    log(f"[{MODEL_NAME}] {EVALUATION_ZH[metrics['evaluation']]}，{len(folds)} 个模型，共 {total_seconds:.1f} s；"
        f"测试 {len(predictions)} 个快照")
    for line in interval_lines(metrics):
        log(line)
    log(f"[{MODEL_NAME}] 只用最近几个快照时的 RMSE（history_check.csv）：" + "；".join(
        f"{k} 个 " + "、".join(f"{r.interval} {r.rmse:.1f} min" for r in rows.itertuples())
        for k, rows in checked.groupby("max_history", sort=False)))
    log.close()
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="训练 LSTM 剩余寿命回归")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"配置文件（默认 {DEFAULT_CONFIG}）")
    parser.add_argument("--split", choices=sorted(SPLIT_SCHEMES), help="划分方案，覆盖配置中的 split")
    parser.add_argument("--epochs", type=int, help="覆盖 [rul.lstm] epochs")
    parser.add_argument("--device", default="cuda", help="训练设备，默认 cuda；没有 GPU 时须显式指定 --device cpu")
    args = parser.parse_args(argv)
    device = resolve_device(args.device)

    config = load_config(args.config)
    scheme = get_split_scheme(args.split or config["split"])
    rul_cfg = {"train_progress": scheme.train_progress} | config["rul"]
    rul_cfg[MODEL_NAME] = dict(rul_cfg[MODEL_NAME])
    if args.epochs is not None:
        rul_cfg[MODEL_NAME]["epochs"] = args.epochs
    intervals = rul_cfg["eval_intervals"]
    train_progress = tuple(rul_cfg["train_progress"])
    test_progress = (min(i[0] for i in intervals), max(i[1] for i in intervals))
    data_root = project_path(config["data_root"])

    try:
        folds = plan_folds(scheme, train_progress, test_progress)
        rul_scheme = replace(scheme, train_progress=train_progress, test_progress=test_progress)
        ends = build_split_table(data_root, rul_scheme, with_features=False)
        history = history_table(data_root, ends, rul_cfg[MODEL_NAME]["seq_len"])
        baselines = compute_health_baselines(data_root, dict.fromkeys(scheme.train_bearings + scheme.test_bearings))
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"错误：{e}") from None

    print(f"划分方案：{scheme.name}，训练寿命进度 {interval_label(train_progress)}，测试 {interval_label(test_progress)}，"
          f"评估区间 {', '.join(interval_label(i) for i in intervals)}；连续快照 {len(history)} 个")
    split_dir = project_path(config["results_dir"]) / "rul" / scheme.name
    train_lstm(folds, ends, history, baselines, config["preprocessor"], rul_cfg, split_dir / MODEL_NAME, device)
    print(pd.read_csv(write_summary(split_dir)).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
