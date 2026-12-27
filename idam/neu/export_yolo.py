"""把 NEU-DET 转换为 YOLO 格式数据集（工单 #11）。

用法（在项目根目录）：
    conda run -n agents python -m idam.neu.export_yolo

按与分类相同的共用划分表（seed 取配置的 split_seed，同时写入 <results_dir>/split.csv）生成：
    <results_dir>/yolo/images/{train,val,test}/、labels/{train,val,test}/、data.yaml
    <results_dir>/yolo/counts.csv   各缺陷类别在各子集中的图片数与框数
重复运行时先删除旧的 images/、labels/ 与 data.yaml。坐标换算见 idam.neu.yolo_dataset。
train_detector 训练前也会调用同一转换，单独运行本命令用于检查转换结果。
"""

import argparse
from pathlib import Path

import pandas as pd

from idam.config import load_config, project_path
from idam.neu.export_split import split_from_config, write_split
from idam.neu.yolo_dataset import export_yolo, yolo_counts

DEFAULT_CONFIG = "configs/neu.toml"


def export_from_config(config: dict) -> tuple[pd.DataFrame, Path]:
    """生成共用划分表与 YOLO 数据集，返回 (划分表, data.yaml 的路径)；数据目录有问题时以 SystemExit 报错。"""
    try:
        split = split_from_config(config)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"错误：{e}") from None
    results_dir = project_path(config["results_dir"])
    write_split(split, results_dir / "split.csv")
    try:
        data_yaml = export_yolo(split, results_dir / "yolo")
    except ValueError as e:
        raise SystemExit(f"错误：{e}") from None
    yolo_counts(data_yaml.parent).to_csv(data_yaml.parent / "counts.csv")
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
