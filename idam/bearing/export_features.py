"""按划分方案导出轴承快照特征表。

用法（在项目根目录）：
    conda run -n agents python -m idam.bearing.export_features
    conda run -n agents python -m idam.bearing.export_features --split fixed_bearing

默认值读自 configs/bearing.toml，命令行参数优先。输出为
<results_dir>/snapshot_features_<split>.csv，每行一个快照，subset 列标明 train / test。
"""

import argparse
from pathlib import Path
import time

from idam.bearing.splits import SPLIT_SCHEMES, build_split_table, get_split_scheme
from idam.config import load_config, project_path

DEFAULT_CONFIG = "configs/bearing.toml"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="导出轴承快照特征表")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"配置文件（默认 {DEFAULT_CONFIG}）")
    parser.add_argument("--data-root", help="XJTU-SY 数据根目录，覆盖配置中的 data_root")
    parser.add_argument("--split", choices=sorted(SPLIT_SCHEMES), help="划分方案，覆盖配置中的 split")
    parser.add_argument("--results-dir", help="输出目录，覆盖配置中的 results_dir")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    config = load_config(args.config)
    data_root = project_path(args.data_root or config["data_root"])
    results_dir = project_path(args.results_dir or config["results_dir"])
    scheme = get_split_scheme(args.split or config["split"])

    print(f"数据目录：{data_root}")
    print(f"划分方案：{scheme.name}")
    start = time.perf_counter()
    try:
        table = build_split_table(data_root, scheme)
    except (FileNotFoundError, ValueError) as e:  # 数据缺失或不完整：只给出原因，不打印堆栈
        raise SystemExit(f"错误：{e}") from None
    elapsed = time.perf_counter() - start

    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"snapshot_features_{scheme.name}.csv"
    table.to_csv(out_path, index=False)

    counts = table.groupby(["subset", "bearing_id"]).size().unstack(0, fill_value=0)
    print(counts.to_string())
    print(f"共 {len(table)} 个快照、{table.shape[1]} 列，用时 {elapsed:.1f} s")
    print(f"已写入 {out_path}")
    return out_path


if __name__ == "__main__":
    main()
