"""在训练快照上拟合轴承特征预处理器（健康基线归一化 + 相关系数筛选 + 标准化 + PCA）。

用法（在项目根目录）：
    conda run -n agents python -m idam.bearing.fit_preprocessor
    conda run -n agents python -m idam.bearing.fit_preprocessor --split fixed_bearing

设置读自 configs/bearing.toml 的 split 与 [preprocessor]。输出到 <results_dir>/：
    preprocessor_<split>.joblib       FeaturePreprocessor，分类训练脚本用 load_or_fit 加载（剩余寿命训练按自己的训练窗口重新拟合）
    preprocessor_<split>.json         筛选结果：保留/去掉的特征、退化趋势相关系数、PCA 解释方差
    health_baselines_<split>.csv      划分方案中全部轴承的健康基线
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from idam.bearing.preprocessing import FeaturePreprocessor, compute_health_baselines
from idam.bearing.splits import SPLIT_SCHEMES, SplitScheme, build_split_table, get_split_scheme
from idam.config import load_config, project_path

DEFAULT_CONFIG = "configs/bearing.toml"


def new_preprocessor(settings: dict, baselines: pd.DataFrame) -> FeaturePreprocessor:
    """按 [preprocessor] 配置构造未拟合的预处理器。"""
    return FeaturePreprocessor(
        corr_threshold=settings["corr_threshold"],
        pca_variance=settings["pca_variance"] if settings["pca"] else None,
        baselines=baselines if settings["baseline_normalize"] else None,
    )


def fit_preprocessor(data_root: Path, scheme: SplitScheme, settings: dict) -> tuple[FeaturePreprocessor, pd.DataFrame]:
    """返回 (拟合好的预处理器, 健康基线)。"""
    table = build_split_table(data_root, scheme)
    bearing_ids = list(dict.fromkeys(scheme.train_bearings + scheme.test_bearings))
    baselines = compute_health_baselines(data_root, bearing_ids)
    preprocessor = new_preprocessor(settings, baselines).fit(table[table["subset"] == "train"])
    return preprocessor, baselines


def output_paths(results_dir: Path, split: str) -> dict[str, Path]:
    """预处理器、筛选结果 JSON、健康基线 CSV 的路径。"""
    return {
        "preprocessor": results_dir / f"preprocessor_{split}.joblib",
        "summary": results_dir / f"preprocessor_{split}.json",
        "baselines": results_dir / f"health_baselines_{split}.csv",
    }


def preprocessor_path(results_dir: Path, split: str) -> Path:
    return output_paths(results_dir, split)["preprocessor"]


def save_outputs(preprocessor: FeaturePreprocessor, baselines: pd.DataFrame, results_dir: Path, split: str) -> dict:
    """写出预处理器、筛选结果 JSON 与健康基线 CSV，返回筛选结果。"""
    paths = output_paths(results_dir, split)
    preprocessor.save(paths["preprocessor"])
    summary = {"split": split, **preprocessor.summary()}
    paths["summary"].write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    baselines.to_csv(paths["baselines"])
    return summary


def load_or_fit(config: dict, scheme: SplitScheme) -> FeaturePreprocessor:
    """读取该划分方案已保存的预处理器；不存在时按 config["preprocessor"] 拟合并保存。供训练脚本调用。"""
    data_root, results_dir = project_path(config["data_root"]), project_path(config["results_dir"])
    path = preprocessor_path(results_dir, scheme.name)
    if path.exists():
        print(f"加载预处理器 {path}")
        return FeaturePreprocessor.load(path)
    print("未找到预处理器，按 [preprocessor] 配置拟合并保存")
    preprocessor, baselines = fit_preprocessor(data_root, scheme, config["preprocessor"])
    save_outputs(preprocessor, baselines, results_dir, scheme.name)
    return preprocessor


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="拟合轴承特征预处理器")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"配置文件（默认 {DEFAULT_CONFIG}）")
    parser.add_argument("--split", choices=sorted(SPLIT_SCHEMES), help="划分方案，覆盖配置中的 split")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    data_root = project_path(config["data_root"])
    results_dir = project_path(config["results_dir"])
    scheme = get_split_scheme(args.split or config["split"])

    try:
        preprocessor, baselines = fit_preprocessor(data_root, scheme, config["preprocessor"])
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"错误：{e}") from None

    summary = save_outputs(preprocessor, baselines, results_dir, scheme.name)
    out_path = preprocessor_path(results_dir, scheme.name)

    print(f"划分方案：{scheme.name}，健康基线归一化：{summary['baseline_normalized']}")
    print(f"输入 {summary['n_input_features']} 个特征：去掉常数 {len(summary['dropped_constant'])} 个、"
          f"高相关 {len(summary['dropped_correlated'])} 个，保留 {len(summary['selected_features'])} 个")
    if "explained_variance_ratio" in summary:
        ratio = summary["explained_variance_ratio"]
        print(f"PCA 保留 {len(ratio)} 个主成分，累计解释方差 {sum(ratio):.3f}")
    print(f"已写入 {out_path}")
    return out_path


if __name__ == "__main__":
    main()
