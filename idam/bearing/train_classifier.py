"""训练随机森林 / SVM 失效部位分类基线。

用法（在项目根目录）：
    conda run -n agents python -m idam.bearing.train_classifier
    conda run -n agents python -m idam.bearing.train_classifier --model svm --split fixed_bearing

训练快照为划分方案的 train 子集（训练轴承 20%~55% 寿命进度），测试为 test 子集（55%~70%）。
特征预处理器读自 results/bearing/preprocessor_<split>.joblib，不存在时先按配置拟合并保存。
每个模型输出到 <results_dir>/cls/<split>/<模型>/：
    model.joblib                 FailureLocationClassifier（含预处理器与健康基线），用 FailureLocationClassifier.load 加载
    metrics.json                 Accuracy、Macro-F1、4×4 混淆矩阵、各类指标、各测试轴承准确率与平均置信度
    predictions.csv              每个测试快照的预测失效部位、置信度与各类概率
    accuracy_over_progress.csv   测试快照按寿命进度分箱的准确率
    confusion_matrix.png、accuracy_over_progress.png
所有模型训练完后汇总到 <results_dir>/cls/<split>/summary.csv。
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from idam.bearing.classifier import MODELS, FailureLocationClassifier, accuracy_over_progress
from idam.bearing.fit_preprocessor import fit_preprocessor, output_paths
from idam.bearing.metadata import FAILURE_LOCATION_ZH, FAILURE_LOCATIONS, get_bearing
from idam.bearing.preprocessing import FeaturePreprocessor
from idam.bearing.splits import SPLIT_SCHEMES, SplitScheme, build_split_table, get_split_scheme
from idam.config import load_config, project_path
from idam.evaluation import classification_metrics
from idam.plotting import plot_confusion_matrix, use_chinese_font

DEFAULT_CONFIG = "configs/bearing.toml"


def load_or_fit_preprocessor(config: dict, data_root: Path, results_dir: Path, scheme: SplitScheme) -> FeaturePreprocessor:
    paths = output_paths(results_dir, scheme.name)
    if paths["preprocessor"].exists():
        print(f"加载预处理器 {paths['preprocessor']}")
        return FeaturePreprocessor.load(paths["preprocessor"])
    print("未找到预处理器，按 [preprocessor] 配置拟合并保存")
    preprocessor, baselines = fit_preprocessor(data_root, scheme, config["preprocessor"])
    paths["summary"].parent.mkdir(parents=True, exist_ok=True)
    paths["summary"].write_text(
        json.dumps({"split": scheme.name, **preprocessor.summary()}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    baselines.to_csv(paths["baselines"])
    preprocessor.save(paths["preprocessor"])
    return preprocessor


def plot_accuracy_over_progress(curve: pd.DataFrame, title: str) -> Figure:
    use_chinese_font()
    mid = (curve["progress_lo"] + curve["progress_hi"]) / 2 * 100
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for bearing_id in [c for c in curve.columns if c.startswith("Bearing")]:
        zh = FAILURE_LOCATION_ZH[get_bearing(bearing_id).failure_location]
        ax.plot(mid, curve[bearing_id], marker="o", lw=1, alpha=0.8, label=f"{bearing_id}（{zh}）")
    ax.plot(mid, curve["accuracy"], color="black", lw=2.5, marker="s", label="全部测试快照")
    ax.set(title=title, xlabel="寿命进度 (%)", ylabel="准确率", ylim=(-0.05, 1.05))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return fig


def train_one(name: str, preprocessor: FeaturePreprocessor, table: pd.DataFrame, cfg: dict, out_dir: Path, split: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    train, test = table[table["subset"] == "train"], table[table["subset"] == "test"]
    clf = FailureLocationClassifier.create(name, preprocessor, cfg.get(name, {})).fit(train)

    pred = clf.predict(test)
    predictions = pd.concat(
        [test[["bearing_id", "snapshot_index", "life_progress", "failure_location"]].rename(
            columns={"failure_location": "true_location"}), pred.rename(columns={"failure_location": "pred_location"})],
        axis=1,
    )
    predictions["correct"] = predictions["true_location"] == predictions["pred_location"]
    predictions.to_csv(out_dir / "predictions.csv", index=False)

    index = {c: i for i, c in enumerate(FAILURE_LOCATIONS)}
    metrics = classification_metrics(
        predictions["true_location"].map(index).tolist(), predictions["pred_location"].map(index).tolist(), FAILURE_LOCATIONS
    )
    train_pred = clf.predict(train)["failure_location"]
    per_bearing = predictions.groupby("bearing_id").agg(
        true_location=("true_location", "first"), n=("correct", "size"),
        accuracy=("correct", "mean"), mean_confidence=("confidence", "mean"),
        most_predicted=("pred_location", lambda s: s.value_counts().idxmax()),
    )
    lo, hi = predictions["life_progress"].min(), predictions["life_progress"].max()
    width = cfg["accuracy_bin_width"]
    edges = np.round(np.arange(np.floor(lo / width) * width, hi + width, width), 6)
    curve = accuracy_over_progress(predictions, edges)
    curve.to_csv(out_dir / "accuracy_over_progress.csv", index=False)

    metrics.update({
        "model": name,
        "split": split,
        "n_train": len(train),
        "train_accuracy": float((train_pred.to_numpy() == train["failure_location"].to_numpy()).mean()),
        "per_bearing": per_bearing.reset_index().to_dict(orient="records"),
        "params": cfg.get(name, {}),
        "preprocessor_outputs": preprocessor.output_names,
    })
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    clf.save(out_dir / "model.joblib")

    zh = [FAILURE_LOCATION_ZH[c] for c in FAILURE_LOCATIONS]
    figures = {
        "confusion_matrix.png": plot_confusion_matrix(
            metrics["confusion_matrix"], zh,
            f"{name} 测试集混淆矩阵（Acc {metrics['accuracy']:.3f}，Macro-F1 {metrics['macro_f1']:.3f}）"),
        "accuracy_over_progress.png": plot_accuracy_over_progress(curve, f"{name} 测试快照准确率随寿命进度变化"),
    }
    for filename, fig in figures.items():
        fig.savefig(out_dir / filename, dpi=150)
        plt.close(fig)

    print(f"[{name}] 训练 {len(train)} 个快照（训练集准确率 {metrics['train_accuracy']:.3f}），"
          f"测试 {len(test)} 个：Accuracy {metrics['accuracy']:.3f}，Macro-F1 {metrics['macro_f1']:.3f}"
          f"（{', '.join(metrics['macro_f1_classes'])}）")
    print(per_bearing.round(3).to_string())
    return metrics


def write_summary(split_dir: Path) -> Path:
    rows = []
    for path in sorted(split_dir.glob("*/metrics.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        row = {"model": m["model"], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
               "train_accuracy": m["train_accuracy"], "n_train": m["n_train"], "n_test": m["n_samples"]}
        row |= {f"acc_{b['bearing_id']}": b["accuracy"] for b in m["per_bearing"]}
        rows.append(row)
    out = split_dir / "summary.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="训练随机森林 / SVM 失效部位分类基线")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"配置文件（默认 {DEFAULT_CONFIG}）")
    parser.add_argument("--split", choices=sorted(SPLIT_SCHEMES), help="划分方案，覆盖配置中的 split")
    parser.add_argument("--model", choices=MODELS, action="append", help="要训练的模型，可重复；默认取配置")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    cfg = config["classifier"]
    data_root = project_path(config["data_root"])
    results_dir = project_path(config["results_dir"])
    scheme = get_split_scheme(args.split or config["split"])

    try:
        table = build_split_table(data_root, scheme)
        preprocessor = load_or_fit_preprocessor(config, data_root, results_dir, scheme)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"错误：{e}") from None

    split_dir = results_dir / "cls" / scheme.name
    for name in args.model or cfg["models"]:
        train_one(name, preprocessor, table, cfg, split_dir / name, scheme.name)
    print(pd.read_csv(write_summary(split_dir)).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
