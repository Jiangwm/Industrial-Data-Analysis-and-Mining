"""训练随机森林 / GBR 剩余寿命回归，并在多个寿命进度区间上评估（见 docs/adr/0002-rul-training-window.md）。

用法（在项目根目录）：
    conda run -n agents python -m idam.bearing.train_rul
    conda run -n agents python -m idam.bearing.train_rul --model gbr --split fixed_bearing
    # 对照：训练窗口取分类所用的 20%~55%，结果写到另一个目录
    conda run -n agents python -m idam.bearing.train_rul --train-progress 0.2 0.55 --results-dir results/bearing/train_20_55

训练数据为划分方案的训练轴承在 [rul] train_progress 内的快照（每个轴承最多 200 个），标签为归一化
剩余寿命；测试数据为测试轴承在 [rul] eval_intervals 覆盖范围（默认 55%~100%）内的全部快照。
训练窗口与测试窗口重叠、且测试轴承也是训练轴承时（同轴承按时间划分），按轴承留一：每个测试轴承
一折，用其余训练轴承训练。每折在自己的训练快照上重新拟合特征预处理器（[preprocessor] 配置）。
每个模型输出到 <results_dir>/rul/<split>/<模型>/：
    model.joblib 或 model_<轴承>.joblib
                       RulPredictor（含预处理器与健康基线）；按轴承留一时每折一个文件，
                       诊断某轴承时用 predictor_path 找到没见过它的那一折
    metrics.json       各区间的 RMSE、MAE、PHM Score、区间覆盖率，分轴承指标，各折训练信息
    predictions.csv    每个测试快照的真实与预测剩余寿命（分钟）及区间
    rul_curves.png     测试轴承预测与真实剩余寿命随时间的对比曲线
各模型各区间的指标汇总到 <results_dir>/rul/<split>/summary.csv。
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pandas as pd

from idam.bearing.fit_preprocessor import new_preprocessor
from idam.bearing.metadata import FAILURE_LOCATION_ZH, get_bearing
from idam.bearing.preprocessing import FeaturePreprocessor, compute_health_baselines
from idam.bearing.rul import DEFAULT_QUANTILES, MODELS, RulPredictor, interval_label, rmse, rul_metrics
from idam.bearing.splits import SPLIT_SCHEMES, SplitScheme, build_split_table, get_split_scheme
from idam.config import load_config, project_path
from idam.plotting import use_chinese_font

DEFAULT_CONFIG = "configs/bearing.toml"
ID_COLUMNS = ["bearing_id", "snapshot_index", "life_progress", "rul_min", "rul_norm"]
SINGLE_MODEL_FILE = "model.joblib"
EVALUATION_ZH = {"leave_one_bearing_out": "按轴承留一", "single_model": "单模型"}  # metrics.json 的 evaluation


def _model_file(held_out: str | None) -> str:
    return SINGLE_MODEL_FILE if held_out is None else f"model_{held_out}.joblib"


@dataclass(frozen=True)
class Fold:
    """用 train_bearings 训练一个模型，预测 test_bearings。held_out 为按轴承留一时留出的轴承。"""

    train_bearings: tuple[str, ...]
    test_bearings: tuple[str, ...]
    held_out: str | None = None

    @property
    def model_file(self) -> str:
        return _model_file(self.held_out)

    def train_rows(self, table: pd.DataFrame) -> pd.DataFrame:
        return table[table["bearing_id"].isin(self.train_bearings)]

    def test_rows(self, table: pd.DataFrame) -> pd.DataFrame:
        return table[table["bearing_id"].isin(self.test_bearings)]


def plan_folds(scheme: SplitScheme, train_progress: Sequence[float], test_progress: Sequence[float]) -> list[Fold]:
    """训练与测试窗口 (lo, hi] 不重叠，或训练、测试轴承不相交时，只训练一个模型；否则按轴承留一，
    保证任何测试快照都不出现在预测它的模型的训练集中。"""
    windows_overlap = train_progress[0] < test_progress[1] and test_progress[0] < train_progress[1]
    if not (windows_overlap and set(scheme.train_bearings) & set(scheme.test_bearings)):
        return [Fold(scheme.train_bearings, scheme.test_bearings)]
    folds = []
    for bearing_id in scheme.test_bearings:
        train = tuple(b for b in scheme.train_bearings if b != bearing_id)
        if not train:
            raise ValueError(f"留出 {bearing_id} 后没有训练轴承")
        folds.append(Fold(train, (bearing_id,), held_out=bearing_id))
    return folds


def predictor_path(model_dir: Path, bearing_id: str) -> Path:
    """诊断 bearing_id 时应加载的模型：按轴承留一训练时为留出它的那一折，否则为 model.joblib。

    Raises:
        FileNotFoundError: 两者都不存在，例如按轴承留一训练后诊断一个不在任何一折中的轴承。
    """
    for path in (model_dir / _model_file(bearing_id), model_dir / SINGLE_MODEL_FILE):
        if path.exists():
            return path
    raise FileNotFoundError(f"{model_dir} 中没有可用于 {bearing_id} 的剩余寿命模型（{_model_file(bearing_id)} 或 {SINGLE_MODEL_FILE}）")


def remove_stale_models(out_dir: Path, keep: set[str]) -> None:
    """删除上次以另一种训练方式留下的模型，避免 predictor_path 找到它们。随机森林 / GBR 与 LSTM 共用。"""
    for path in [out_dir / SINGLE_MODEL_FILE, *out_dir.glob("model_Bearing*.joblib")]:
        if path.exists() and path.name not in keep:
            path.unlink()


def plot_rul_curves(predictions: pd.DataFrame, intervals: list[list[float]], quantiles: Sequence[float], title: str) -> Figure:
    """每个测试轴承一个子图：横轴为已运行时间（分钟），画真实与预测剩余寿命及预测区间。"""
    use_chinese_font()
    bearings = list(dict.fromkeys(predictions["bearing_id"]))
    ncols = min(3, len(bearings))
    nrows = math.ceil(len(bearings) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.8 * nrows), squeeze=False)
    band = f"预测区间（{quantiles[0]:g}~{quantiles[1]:g} 分位数）"
    for ax, bearing_id in zip(axes.flat, bearings):
        rows = predictions[predictions["bearing_id"] == bearing_id].sort_values("snapshot_index")
        bearing = get_bearing(bearing_id)
        elapsed = rows["snapshot_index"]
        ax.fill_between(elapsed, rows["rul_lower_min"], rows["rul_upper_min"], color="tab:orange", alpha=0.25, label=band)
        ax.plot(elapsed, rows["rul_min"], color="black", lw=2, label="真实剩余寿命")
        ax.plot(elapsed, rows["rul_pred_min"], color="tab:orange", lw=1.5, marker=".", ms=4, label="预测剩余寿命")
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


def fold_record(fold: Fold, train: pd.DataFrame, train_pred, preprocessor: FeaturePreprocessor) -> dict:
    """metrics.json 中一折的训练信息。train 为该折的训练快照（LSTM 为训练序列的终点），train_pred 为模型对它们的
    归一化剩余寿命预测。随机森林 / GBR 与 LSTM（train_rul_lstm）共用。"""
    return {
        "model_file": fold.model_file,
        "train_bearings": list(fold.train_bearings),
        "test_bearings": list(fold.test_bearings),
        "n_train": len(train),
        "train_rul_norm_range": [float(train["rul_norm"].min()), float(train["rul_norm"].max())],
        "train_rmse_norm": rmse(train_pred, train["rul_norm"]),
        "preprocessor_outputs": preprocessor.output_names,
    }


def write_rul_results(
    name: str, predictions: pd.DataFrame, fold_info: list[dict], leave_one_out: bool, rul_cfg: dict, params: dict,
    out_dir: Path, extra: dict | None = None,
) -> dict:
    """写出 predictions.csv、metrics.json 与 rul_curves.png 并返回 metrics；随机森林 / GBR 与 LSTM 共用，保证格式一致。

    predictions 为每个测试快照一行（ID_COLUMNS 与 RulPredictor.predict 的列），fold_info 为各折的 fold_record
    （可另加字段），extra 为写在 folds 与 params 之间的模型专有字段。
    """
    intervals = rul_cfg["eval_intervals"]
    quantiles = rul_cfg.get("quantiles", DEFAULT_QUANTILES)
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    metrics = {
        "model": name,
        "split": out_dir.parent.name,
        "evaluation": "leave_one_bearing_out" if leave_one_out else "single_model",
        "train_progress": list(rul_cfg["train_progress"]),
        "n_test": len(predictions),
        "test_rul_norm_pred_range": [float(predictions["rul_norm_pred"].min()), float(predictions["rul_norm_pred"].max())],
        "quantiles": list(quantiles),
        "intervals": rul_metrics(predictions, intervals),
        "folds": fold_info,
        **(extra or {}),
        "params": params,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    how = EVALUATION_ZH[metrics["evaluation"]]
    fig = plot_rul_curves(predictions, intervals, quantiles, f"{name} 测试轴承剩余寿命预测（{out_dir.parent.name}，{how}）")
    fig.savefig(out_dir / "rul_curves.png", dpi=150)
    plt.close(fig)
    return metrics


def interval_lines(metrics: dict) -> list[str]:
    """各评估区间的指标，每个区间一行，用于打印或写入训练日志。"""
    return [
        f"  {label}：n={m['n']}，RMSE {m['rmse']:.1f} min，MAE {m['mae']:.1f} min，"
        f"PHM Score {m['phm_score']:.3g}，区间覆盖率 {m['interval_coverage']:.2f}"
        for label, m in metrics["intervals"].items()
    ]


def train_one(
    name: str, folds: list[tuple[Fold, FeaturePreprocessor]], train: pd.DataFrame, test: pd.DataFrame,
    rul_cfg: dict, out_dir: Path,
) -> dict:
    """按各折训练一个模型并写出全部结果，out_dir 为 <results_dir>/rul/<划分方案>/<模型>。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    quantiles = rul_cfg.get("quantiles", DEFAULT_QUANTILES)
    params = rul_cfg.get(name, {})

    parts, fold_info = [], []
    for fold, preprocessor in folds:
        fold_train, fold_test = fold.train_rows(train), fold.test_rows(test)
        predictor = RulPredictor.create(name, preprocessor, params, quantiles).fit(fold_train)
        predictor.save(out_dir / fold.model_file)
        parts.append(pd.concat([fold_test[ID_COLUMNS], predictor.predict(fold_test)], axis=1))
        fold_info.append(fold_record(fold, fold_train, predictor.predict(fold_train)["rul_norm_pred"], preprocessor))
    remove_stale_models(out_dir, keep={fold.model_file for fold, _ in folds})

    leave_one_out = any(fold.held_out for fold, _ in folds)
    predictions = pd.concat(parts)
    metrics = write_rul_results(name, predictions, fold_info, leave_one_out, rul_cfg, params, out_dir)

    print(f"[{name}] {EVALUATION_ZH[metrics['evaluation']]}，{len(folds)} 个模型，每个训练 "
          f"{min(f['n_train'] for f in fold_info)}~{max(f['n_train'] for f in fold_info)} 个快照；"
          f"测试 {len(predictions)} 个快照")
    for line in interval_lines(metrics):
        print(line)
    return metrics


def write_summary(split_dir: Path) -> Path:
    rows = []
    for path in sorted(split_dir.glob("*/metrics.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        for label, entry in m["intervals"].items():
            rows.append(
                {"model": m["model"], "evaluation": m["evaluation"], "train_progress": interval_label(m["train_progress"]),
                 "interval": label} | {k: v for k, v in entry.items() if k != "per_bearing"}
            )
    out = split_dir / "summary.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="训练随机森林 / GBR 剩余寿命回归")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"配置文件（默认 {DEFAULT_CONFIG}）")
    parser.add_argument("--split", choices=sorted(SPLIT_SCHEMES), help="划分方案，覆盖配置中的 split")
    parser.add_argument("--model", choices=MODELS, action="append", help="要训练的模型，可重复；默认取配置")
    parser.add_argument("--train-progress", nargs=2, type=float, metavar=("LO", "HI"),
                        help="训练寿命进度区间，覆盖 [rul] train_progress，如 0.2 0.55")
    parser.add_argument("--results-dir", help="输出目录，覆盖配置中的 results_dir（对照实验时避免覆盖主结果）")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    scheme = get_split_scheme(args.split or config["split"])
    rul_cfg = {"train_progress": scheme.train_progress} | config["rul"]
    if args.train_progress:
        rul_cfg["train_progress"] = args.train_progress
    intervals = rul_cfg["eval_intervals"]
    train_progress = tuple(rul_cfg["train_progress"])
    test_progress = (min(i[0] for i in intervals), max(i[1] for i in intervals))
    data_root = project_path(config["data_root"])

    try:
        folds = plan_folds(scheme, train_progress, test_progress)
        rul_scheme = replace(scheme, train_progress=train_progress, test_progress=test_progress)
        table = build_split_table(data_root, rul_scheme)
        baselines = compute_health_baselines(data_root, dict.fromkeys(scheme.train_bearings + scheme.test_bearings))
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"错误：{e}") from None

    print(f"划分方案：{scheme.name}，训练寿命进度 {interval_label(train_progress)}，测试 {interval_label(test_progress)}，"
          f"评估区间 {', '.join(interval_label(i) for i in intervals)}")
    train, test = table[table["subset"] == "train"], table[table["subset"] == "test"]
    # 每折的预处理器只在该折训练快照上拟合，各模型共用
    fold_preprocessors = [(fold, new_preprocessor(config["preprocessor"], baselines).fit(fold.train_rows(train))) for fold in folds]
    split_dir = project_path(args.results_dir or config["results_dir"]) / "rul" / scheme.name
    for name in args.model or rul_cfg["models"]:
        train_one(name, fold_preprocessors, train, test, rul_cfg, split_dir / name)
    print(pd.read_csv(write_summary(split_dir)).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
