"""把 NEU-DET 转换为 YOLO 格式数据集（工单 #11）。

用法（在项目根目录）：
    conda run -n agents python -m idam.neu.export_yolo

按与分类相同的共用划分表（seed 取配置的 split_seed，同时写入 <results_dir>/split.csv）生成：
    <results_dir>/yolo/images/{train,val,test}/、labels/{train,val,test}/、data.yaml
    <results_dir>/yolo/counts.csv   各缺陷类别在各子集中的图片数与框数
重复运行时先删除旧的 images/、labels/ 与 data.yaml。坐标换算见 idam.neu.yolo_dataset。
train_detector 训练前也会调用同一转换，单独运行本命令用于检查转换结果；train_detector --eval-only 不转换，
用 read_exported 读取已生成的数据集。
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml

from idam.config import load_config, project_path
from idam.neu.dataset import SUBSETS
from idam.neu.export_split import read_split, split_from_config, write_split
from idam.neu.yolo_dataset import DATA_YAML, export_yolo, yolo_counts

DEFAULT_CONFIG = "configs/neu.toml"


def split_path(config: dict) -> Path:
    return project_path(config["results_dir"]) / "split.csv"


def data_yaml_path(config: dict) -> Path:
    """生成的 data.yaml 的位置：<results_dir>/yolo/data.yaml。"""
    return project_path(config["results_dir"]) / "yolo" / DATA_YAML


def export_from_config(config: dict) -> tuple[pd.DataFrame, Path]:
    """生成共用划分表与 YOLO 数据集，返回 (划分表, data.yaml 的路径)；数据目录有问题时以 SystemExit 报错。"""
    try:
        split = split_from_config(config)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"错误：{e}") from None
    write_split(split, split_path(config))
    try:
        data_yaml = export_yolo(split, data_yaml_path(config).parent)
    except ValueError as e:
        raise SystemExit(f"错误：{e}") from None
    yolo_counts(data_yaml.parent).to_csv(data_yaml.parent / "counts.csv")
    return split, data_yaml


def read_exported(config: dict) -> tuple[pd.DataFrame, Path]:
    """读取已生成的划分表与 YOLO 数据集，不重新生成也不写任何文件；返回值同 export_from_config。

    split.csv 或 data.yaml 不存在、data.yaml 的 path 不是它所在的目录（如移动了仓库），或 split.csv 中某个子集的
    图片编号与 yolo/images/<子集>/ 下的图片不一致时，以 SystemExit 报错并提示先运行 python -m idam.neu.export_yolo。
    """
    split_csv, data_yaml = split_path(config), data_yaml_path(config)
    missing = [str(p) for p in (split_csv, data_yaml) if not p.is_file()]
    if missing:
        raise SystemExit(f"错误：找不到 {'、'.join(missing)}，请先运行 python -m idam.neu.export_yolo 生成 YOLO 数据集")
    recorded = yaml.safe_load(data_yaml.read_text(encoding="utf-8")).get("path")
    if recorded != data_yaml.parent.resolve().as_posix():
        raise SystemExit(f"错误：{data_yaml} 中的 path 为 {recorded}，不是它所在的目录，"
                         "请重新运行 python -m idam.neu.export_yolo")
    split = read_split(split_csv)
    for subset in SUBSETS:
        expected = set(split.loc[split["subset"] == subset, "image_id"])
        found = {p.stem for p in (data_yaml.parent / "images" / subset).glob("*.jpg")}
        if found != expected:
            raise SystemExit(f"错误：{data_yaml.parent} 中 {subset} 子集的图片与 {split_csv} 不一致，"
                             "请重新运行 python -m idam.neu.export_yolo")
    return split, data_yaml


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="NEU-DET 转换为 YOLO 格式数据集")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"配置文件（默认 {DEFAULT_CONFIG}）")
    args = parser.parse_args(argv)

    _, data_yaml = export_from_config(load_config(args.config))
    print(yolo_counts(data_yaml.parent).to_string())
    print(f"已写入 {data_yaml}")
    return data_yaml


if __name__ == "__main__":
    main()
