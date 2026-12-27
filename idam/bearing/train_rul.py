"""训练随机森林 / GBR 剩余寿命回归，并在多个寿命进度区间上评估。

用法（在项目根目录）：
    conda run -n agents python -m idam.bearing.train_rul
    conda run -n agents python -m idam.bearing.train_rul --model gbr --split fixed_bearing

训练数据为划分方案的 train 子集（训练轴承 20%~55% 寿命进度），标签为归一化剩余寿命；
测试数据为 test 轴承在 [rul] eval_intervals 覆盖范围（默认 55%~100%）内的全部快照。
特征预处理器沿用 results/bearing/preprocessor_<split>.joblib，不存在时先拟合并保存。
每个模型输出到 <results_dir>/rul/<split>/<模型>/：
    model.joblib       RulPredictor（含预处理器与健康基线），用 RulPredictor.load 加载
    metrics.json       各区间的 RMSE、MAE、PHM Score、区间覆盖率，及分轴承指标
    predictions.csv    每个测试快照的真实与预测剩余寿命（分钟）及区间
    rul_curves.png     测试轴承预测与真实剩余寿命随时间的对比曲线
各模型各区间的指标汇总到 <results_dir>/rul/<split>/summary.csv。
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from idam.bearing.dataset import build_snapshot_table, check_bearing_data
from idam.bearing.fit_preprocessor import load_or_fit
from idam.bearing.metadata import FAILURE_LOCATION_ZH, get_bearing
from idam.bearing.preprocessing import FeaturePreprocessor
from idam.bearing.rul import MODELS, RulPredictor, interval_label, rul_metrics
from idam.bearing.splits import SPLIT_SCHEMES, SplitScheme, get_split_scheme
from idam.config import load_config, project_path
from idam.plotting import use_chinese_font

DEFAULT_CONFIG = "configs/bearing.toml"
ID_COLUMNS = ["bearing_id", "snapshot_index", "life_progress", "rul_min", "rul_norm"]


def evaluation_progress(scheme: SplitScheme, intervals: list[list[float]]) -> tuple[float, float]:
    """测试快照的寿命进度范围：覆盖全部评估区间。训练与测试轴承相同时，不得与训练窗口重叠。"""
    lo, hi = min(i[0] for i in intervals), max(i[1] for i in intervals)
    if set(scheme.train_bearings) & set(scheme.test_bearings) and lo < scheme.train_progress[1]:
        raise ValueError(
            f"划分方案 {scheme.name} 的训练与测试轴承有重叠，评估区间起点 {lo:g} "
            f"不能早于训练窗口终点 {scheme.train_progress[1]:g}"
        )
    return lo, hi


def build_tables(data_root: Path, scheme: SplitScheme, progress: tuple[float, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(训练快照特征表, 测试快照特征表)。"""
    check_bearing_data(data_root, dict.fromkeys(scheme.train_bearings + scheme.test_bearings))
    train = build_snapshot_table(
        data_root, scheme.train_bearings, scheme.train_progress, max_snapshots=scheme.train_max_snapshots
    )
    test = build_snapshot_table(data_root, scheme.test_bearings, progress)
    return train, test


def plot_rul_curves(predictions: pd.DataFrame, intervals: list[list[float]], quantiles: list[float], title: str) -> Figure:
    """每个测试轴承一个子图：横轴为已运行时间（分钟），画真实与预测剩余寿命及预测区间。"""
    use_chinese_font()
    bearings = list(dict.fromkeys(predictions["bearing_id"]))
    ncols = min(3, len(bearings))
    nrows = math.ceil(len(bearings) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.8 * nrows), squeeze=False)
    band = f"预测区间（{quantiles[0]:g}~{quantiles[1]:g} 分位数）"
    for ax, bearing_id in zip(axes.flat, bearings):
        g = predictions[predictions["bearing_id"] == bearing_id].sort_values("snapshot_index")
        bearing = get_bearing(bearing_id)
        t = g["snapshot_index"]
        ax.fill_between(t, g["rul_lower_min"], g["rul_upper_min"], color="tab:orange", alpha=0.25, label=band)
        ax.plot(t, g["rul_min"], color="black", lw=2, label="真实剩余寿命")
        ax.plot(t, g["rul_pred_min"], color="tab:orange", lw=1.5, marker=".", ms=4, label="预测剩余寿命")
        # 标出各评估区间的右端点（不含 100%），区分 55%~70% 与之后的部分
        for hi in sorted({i[1] for i in intervals if i[1] < 1.0}):
            ax.axvline(hi * bearing.lifetime_min, color="gray", ls="--", lw=1)
            ax.text(hi * bearing.lifetime_min, ax.get_ylim()[1], f" {hi:.0%}", va="top", fontsize=8, color="gray")
        zh = FAILURE_LOCATION_ZH[bearing.failure_location]
        ax.set(title=f"{bearing_id}（{zh}，总寿命 {bearing.lifetime_min} min）",
               xlabel="已运行时间 (min)", ylabel="剩余寿命 (min)")
        ax.grid(alpha=0.3)
    spare = list(axes.flat)[len(bearings):]
    for ax in spare:
        ax.axis("off")
    # 有空子图时把图例放在空子图里，避免遮住曲线
    handles, labels = axes.flat[0].get_legend_handles_labels()
    (spare[0] if spare else axes.flat[0]).legend(handles, labels, fontsize=9, loc="center" if spare else "upper right")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def train_one(
    name: str, preprocessor: FeaturePreprocessor, train: pd.DataFrame, test: pd.DataFrame,
    rul_cfg: dict, out_dir: Path,
) -> dict:
    """训练一个模型并写出全部结果，out_dir 为 <results_dir>/rul/<划分方案>/<模型>。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    intervals, quantiles = rul_cfg["eval_intervals"], rul_cfg["quantiles"]
    params = rul_cfg.get(name, {})
    predictor = RulPredictor.create(name, preprocessor, params, quantiles).fit(train)

    predictions = pd.concat([test[ID_COLUMNS], predictor.predict(test)], axis=1)
    predictions.to_csv(out_dir / "predictions.csv", index=False)

    train_pred = predictor.predict(train)["rul_norm_pred"].to_numpy()
    metrics = {
        "model": name,
        "split": out_dir.parent.name,
        "n_train": len(train),
        "n_test": len(test),
        "train_rul_norm_range": [float(train["rul_norm"].min()), float(train["rul_norm"].max())],
        "train_rmse_norm": float(np.sqrt(np.mean((train_pred - train["rul_norm"].to_numpy()) ** 2))),
        "test_rul_norm_pred_range": [float(predictions["rul_norm_pred"].min()), float(predictions["rul_norm_pred"].max())],
        "quantiles": quantiles,
        "intervals": rul_metrics(predictions, intervals),
        "params": params,
        "preprocessor_outputs": preprocessor.output_names,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    predictor.save(out_dir / "model.joblib")

    fig = plot_rul_curves(predictions, intervals, quantiles, f"{name} 测试轴承剩余寿命预测（{out_dir.parent.name}）")
    fig.savefig(out_dir / "rul_curves.png", dpi=150)
    plt.close(fig)

    print(f"[{name}] 训练 {len(train)} 个快照（归一化剩余寿命 {metrics['train_rul_norm_range'][0]:.2f}~"
          f"{metrics['train_rul_norm_range'][1]:.2f}，训练 RMSE {metrics['train_rmse_norm']:.3f}），测试 {len(test)} 个")
    for label, m in metrics["intervals"].items():
        print(f"  {label}：n={m['n']}，RMSE {m['rmse']:.1f} min，MAE {m['mae']:.1f} min，"
              f"PHM Score {m['phm_score']:.3g}，区间覆盖率 {m['interval_coverage']:.2f}")
    return metrics


def write_summary(split_dir: Path) -> Path:
    rows = []
    for path in sorted(split_dir.glob("*/metrics.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        for label, entry in m["intervals"].items():
            rows.append({"model": m["model"], "interval": label} | {k: v for k, v in entry.items() if k != "per_bearing"})
    out = split_dir / "summary.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="训练随机森林 / GBR 剩余寿命回归")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"配置文件（默认 {DEFAULT_CONFIG}）")
    parser.add_argument("--split", choices=sorted(SPLIT_SCHEMES), help="划分方案，覆盖配置中的 split")
    parser.add_argument("--model", choices=MODELS, action="append", help="要训练的模型，可重复；默认取配置")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    rul_cfg = config["rul"]
    scheme = get_split_scheme(args.split or config["split"])

    try:
        progress = evaluation_progress(scheme, rul_cfg["eval_intervals"])
        train, test = build_tables(project_path(config["data_root"]), scheme, progress)
        preprocessor = load_or_fit(config, scheme)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"错误：{e}") from None

    print(f"划分方案：{scheme.name}，测试寿命进度 {interval_label(progress)}，"
          f"评估区间 {', '.join(interval_label(i) for i in rul_cfg['eval_intervals'])}")
    split_dir = project_path(config["results_dir"]) / "rul" / scheme.name
    for name in args.model or rul_cfg["models"]:
        train_one(name, preprocessor, train, test, rul_cfg, split_dir / name)
    print(pd.read_csv(write_summary(split_dir)).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
