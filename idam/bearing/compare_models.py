"""汇总全部轴承模型的对比表与对比图（报告表 4-2、表 4-3 与图 4-4），只读取各训练命令写出的指标文件。

用法（在项目根目录，先运行各训练命令）：
    conda run -n agents python -m idam.bearing.compare_models
    conda run -n agents python -m idam.bearing.compare_models --split fixed_bearing

读取：
    <results_dir>/cls/<split>/<模型>/metrics.json、accuracy_over_progress.csv
        失效部位分类：train_classifier（随机森林 / SVM）、train_cnn（cnn1d）、train_rnn（rnn、lstm）
    <results_dir>/rul/<split>/<模型>/metrics.json
        剩余寿命回归：train_rul（随机森林 / GBR）、train_rul_lstm（lstm）
写出到 <results_dir>/comparison/<split>/：
    classification.csv          每个分类模型一行：Accuracy、Macro-F1、训练集准确率、训练 / 测试快照数、各测试轴承准确率
    regression.csv              每个回归模型每个评估区间一行：RMSE、MAE、bias、PHM Score、区间覆盖率
    accuracy_over_progress.csv  各分类模型按寿命进度分箱的准确率（长表）
    accuracy_over_progress.png  各分类模型在测试窗口上的准确率随寿命进度变化（全部测试快照与每个测试轴承）
分类模型按 随机森林、SVM、1D-CNN、RNN、LSTM，回归模型按 随机森林、GBR、LSTM 排列，其他模型按名称排在后面。
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pandas as pd

from idam.bearing.metadata import FAILURE_LOCATION_ZH, get_bearing
from idam.bearing.splits import SPLIT_SCHEMES, get_split_scheme
from idam.config import load_config, project_path
from idam.plotting import use_chinese_font

DEFAULT_CONFIG = "configs/bearing.toml"
DISPLAY_NAMES = {
    "random_forest": "随机森林", "svm": "SVM", "cnn1d": "1D-CNN", "rnn": "RNN", "lstm": "LSTM", "gbr": "GBR",
}
CLASSIFICATION_ORDER = ("random_forest", "svm", "cnn1d", "rnn", "lstm")  # 报告表 4-2 的行顺序
REGRESSION_ORDER = ("random_forest", "gbr", "lstm")  # 报告表 4-3 的行顺序


def _model_dirs(task_dir: Path, order: tuple[str, ...]) -> list[Path]:
    """task_dir 下含 metrics.json 的模型目录，按 order 排序，不在 order 中的按名称排在后面。"""
    dirs = [p.parent for p in task_dir.glob("*/metrics.json")]
    return sorted(dirs, key=lambda d: (order.index(d.name) if d.name in order else len(order), d.name))


def _read_metrics(model_dir: Path) -> dict:
    return json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))


def classification_table(cls_dir: Path) -> pd.DataFrame:
    """<results_dir>/cls/<split> 下各分类模型的指标，每个模型一行。"""
    rows = []
    for model_dir in _model_dirs(cls_dir, CLASSIFICATION_ORDER):
        m = _read_metrics(model_dir)
        row = {
            "model": m["model"], "name": DISPLAY_NAMES.get(m["model"], m["model"]),
            "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "train_accuracy": m["train_accuracy"],
            "n_train": m["n_train"], "n_val": m.get("n_val"), "n_test": m["n_samples"],
            "best_epoch": m.get("best_epoch"), "train_seconds": m.get("train_seconds"),
        }
        row |= {f"acc_{b['bearing_id']}": b["accuracy"] for b in m["per_bearing"]}
        rows.append(row)
    return pd.DataFrame(rows)


def regression_table(rul_dir: Path) -> pd.DataFrame:
    """<results_dir>/rul/<split> 下各回归模型在每个评估区间的指标，每个模型每个区间一行。"""
    rows = []
    for model_dir in _model_dirs(rul_dir, REGRESSION_ORDER):
        m = _read_metrics(model_dir)
        for interval, entry in m["intervals"].items():
            rows.append({
                "model": m["model"], "name": DISPLAY_NAMES.get(m["model"], m["model"]),
                "evaluation": m["evaluation"], "interval": interval,
            } | {k: v for k, v in entry.items() if k != "per_bearing"})
    return pd.DataFrame(rows)


def accuracy_curves(cls_dir: Path) -> pd.DataFrame:
    """各分类模型的 accuracy_over_progress.csv 纵向拼接，加 model、name 两列。"""
    parts = [
        pd.read_csv(d / "accuracy_over_progress.csv").assign(model=d.name, name=DISPLAY_NAMES.get(d.name, d.name))
        for d in _model_dirs(cls_dir, CLASSIFICATION_ORDER) if (d / "accuracy_over_progress.csv").exists()
    ]
    if not parts:
        raise FileNotFoundError(f"{cls_dir} 下没有 accuracy_over_progress.csv")
    curves = pd.concat(parts, ignore_index=True)
    first = ["model", "name", "progress_lo", "progress_hi", "n", "accuracy"]
    return curves[first + [c for c in curves.columns if c not in first]]


def plot_accuracy_comparison(curves: pd.DataFrame, title: str) -> Figure:
    """第一个子图为全部测试快照，其后每个测试轴承一个子图；每个模型一条准确率随寿命进度变化的曲线。"""
    use_chinese_font()
    bearings = [c for c in curves.columns if c.startswith("Bearing")]
    panels = ["accuracy", *bearings]
    ncols = min(3, len(panels))
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.6 * nrows), squeeze=False, sharey=True)
    models = list(dict.fromkeys(curves["model"]))
    markers = "osD^v<>p*"
    for ax, panel in zip(axes.flat, panels):
        for k, model in enumerate(models):
            rows = curves[curves["model"] == model]
            # 准确率常常都在 1.0 重合：各模型在横轴上左右错开一点（不改变纵轴数值），便于分辨
            mid = (rows["progress_lo"] + rows["progress_hi"]) / 2 * 100 + (k - (len(models) - 1) / 2) * 0.2
            ax.plot(mid, rows[panel], marker=markers[k % len(markers)], ms=5, lw=1.3, alpha=0.85,
                    label=rows["name"].iloc[0])
        if panel == "accuracy":
            ax.set_title("全部测试快照")
        else:
            ax.set_title(f"{panel}（{FAILURE_LOCATION_ZH[get_bearing(panel).failure_location]}）")
        ax.set(xlabel="寿命进度 (%)", ylabel="准确率", ylim=(-0.08, 1.08))
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=8, loc="lower left")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def compare(results_dir: Path, split: str) -> dict[str, Path]:
    """写出对比表与对比图，返回 {文件名: 路径}。分类或回归结果目录不存在时跳过对应的表。"""
    out_dir = results_dir / "comparison" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    cls_dir, rul_dir = results_dir / "cls" / split, results_dir / "rul" / split
    written = {}
    if _model_dirs(cls_dir, CLASSIFICATION_ORDER):
        classification_table(cls_dir).to_csv(out_dir / "classification.csv", index=False)
        curves = accuracy_curves(cls_dir)
        curves.to_csv(out_dir / "accuracy_over_progress.csv", index=False)
        fig = plot_accuracy_comparison(curves, f"各分类模型测试快照准确率随寿命进度变化（{split}）")
        fig.savefig(out_dir / "accuracy_over_progress.png", dpi=150)
        plt.close(fig)
        written |= {n: out_dir / n for n in ("classification.csv", "accuracy_over_progress.csv", "accuracy_over_progress.png")}
    if _model_dirs(rul_dir, REGRESSION_ORDER):
        regression_table(rul_dir).to_csv(out_dir / "regression.csv", index=False)
        written["regression.csv"] = out_dir / "regression.csv"
    if not written:
        raise FileNotFoundError(f"{cls_dir} 与 {rul_dir} 下都没有模型的 metrics.json，请先运行训练命令")
    return written


def main(argv: list[str] | None = None) -> dict[str, Path]:
    parser = argparse.ArgumentParser(description="汇总轴承分类与剩余寿命模型的对比表与对比图")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"配置文件（默认 {DEFAULT_CONFIG}）")
    parser.add_argument("--split", choices=sorted(SPLIT_SCHEMES), help="划分方案，覆盖配置中的 split")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    split = get_split_scheme(args.split or config["split"]).name
    try:
        written = compare(project_path(config["results_dir"]), split)
    except FileNotFoundError as e:
        raise SystemExit(f"错误：{e}") from None
    for name, path in written.items():
        if name.endswith(".csv") and name != "accuracy_over_progress.csv":
            print(f"{name}：")
            print(pd.read_csv(path).round(3).to_string(index=False))
    print(f"已写入 {', '.join(str(p) for p in written.values())}")
    return written


if __name__ == "__main__":
    main()
