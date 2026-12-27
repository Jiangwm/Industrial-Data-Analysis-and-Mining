"""在训练快照上拟合轴承特征预处理器（健康基线归一化 + 相关系数筛选 + 标准化 + PCA）。

用法（在项目根目录）：
    conda run -n agents python -m idam.bearing.fit_preprocessor
    conda run -n agents python -m idam.bearing.fit_preprocessor --split fixed_bearing

设置读自 configs/bearing.toml 的 split 与 [preprocessor]。输出到 <results_dir>/：
    preprocessor_<split>.joblib       FeaturePreprocessor，训练脚本用 FeaturePreprocessor.load 加载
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


def fit_preprocessor(data_root: Path, scheme: SplitScheme, settings: dict) -> tuple[FeaturePreprocessor, pd.DataFrame]:
    """返回 (拟合好的预处理器, 健康基线)。"""
    table = build_split_table(data_root, scheme)
    bearing_ids = list(dict.fromkeys(scheme.train_bearings + scheme.test_bearings))
    baselines = compute_health_baselines(data_root, bearing_ids)
    preprocessor = FeaturePreprocessor(
        corr_threshold=settings["corr_threshold"],
        pca_variance=settings["pca_variance"] if settings["pca"] else None,
        baselines=baselines if settings["baseline_normalize"] else None,
    )
    preprocessor.fit(table[table["subset"] == "train"])
    return preprocessor, baselines


def preprocessor_path(results_dir: Path, split: str) -> Path:
    return results_dir / f"preprocessor_{split}.joblib"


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

    out_path = preprocessor.save(preprocessor_path(results_dir, scheme.name))
    summary = {"split": scheme.name, **preprocessor.summary()}
    (results_dir / f"preprocessor_{scheme.name}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    baselines.to_csv(results_dir / f"health_baselines_{scheme.name}.csv")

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
