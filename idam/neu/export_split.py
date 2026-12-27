"""导出 NEU-CLS 与 NEU-DET 共用的划分表。

用法（在项目根目录）：
    conda run -n agents python -m idam.neu.export_split

输出 <results_dir>/split.csv，每行一个图片编号，路径相对项目根目录。分类（#9）与检测（#11）都按这份划分。
"""

import argparse
from pathlib import Path

import pandas as pd

from idam.config import load_config, project_path, project_relative
from idam.neu.dataset import build_split_table
from idam.neu.eda import split_counts

DEFAULT_CONFIG = "configs/neu.toml"
PATH_COLUMNS = ("cls_path", "det_image", "det_annotation")


def split_from_config(config: dict) -> pd.DataFrame:
    return build_split_table(
        project_path(config["cls_dir"]), project_path(config["det_dir"]), seed=config["split_seed"]
    )


def write_split(table: pd.DataFrame, out_path: Path) -> Path:
    out = table.copy()
    for col in PATH_COLUMNS:
        out[col] = out[col].map(project_relative)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return out_path


def read_split(path: Path) -> pd.DataFrame:
    """读入 write_split 写出的划分表，路径列按项目根目录解析为 Path。"""
    table = pd.read_csv(path)
    for col in PATH_COLUMNS:
        table[col] = table[col].map(project_path)
    return table


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="导出 NEU 共用划分表")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"配置文件（默认 {DEFAULT_CONFIG}）")
    args = parser.parse_args(argv)
    config = load_config(args.config)

    try:
        table = split_from_config(config)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"错误：{e}") from None
    out_path = write_split(table, project_path(config["results_dir"]) / "split.csv")

    print(split_counts(table).to_string())
    print(f"共 {len(table)} 张图，已写入 {out_path}")
    return out_path


if __name__ == "__main__":
    main()
