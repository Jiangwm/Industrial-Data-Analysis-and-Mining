"""轴承快照特征的健康基线归一化与可保存的特征预处理器（相关系数筛选 + 标准化 + 可选 PCA）。

健康基线：每个轴承前 10% 寿命进度内快照特征的均值（GLOSSARY.md）。在线使用时，前 10% 的快照
早于分类所用的 20%~55% / 55%~70% 窗口就已采集，因此测试轴承也可以用自己的健康基线。
"""

from collections.abc import Iterable
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from idam.bearing.dataset import build_snapshot_table
from idam.bearing.metadata import CHANNELS

HEALTH_PROGRESS = (0.0, 0.10)
# 有正有负、相对零点对称的特征，除以基线没有意义，改为与基线的差
SIGNED_FEATURES = ("mean", "skewness", "spec_skewness")


def feature_columns(table: pd.DataFrame) -> list[str]:
    """快照特征表中的特征列（h_*、v_*），保持原有顺序。"""
    prefixes = tuple(f"{c}_" for c in CHANNELS)
    return [c for c in table.columns if c.startswith(prefixes)]


def is_signed_feature(column: str) -> bool:
    """特征列（如 h_skewness）是否有正有负、相对零点对称：这类特征相对健康基线取差值，其余取倍数。"""
    return column.split("_", 1)[1] in SIGNED_FEATURES


def compute_health_baselines(data_root: str | Path, bearing_ids: Iterable[str]) -> pd.DataFrame:
    """各轴承的健康基线，行索引为 bearing_id，列为特征。"""
    table = build_snapshot_table(data_root, list(bearing_ids), progress=HEALTH_PROGRESS)
    return table.groupby("bearing_id")[feature_columns(table)].mean()


def combine_baselines(saved: pd.DataFrame, extra: pd.DataFrame | None) -> pd.DataFrame:
    """保存的健康基线 saved 加上调用方传入的 extra，同一轴承两边都有时取 extra；extra 为 None 时返回 saved。

    例如在线诊断一个新轴承时，传入它自己的健康基线。
    """
    if extra is None:
        return saved
    return pd.concat([saved.drop(index=extra.index, errors="ignore"), extra])


def require_baselines(baselines: pd.DataFrame, bearing_ids: Iterable[str]) -> None:
    """bearing_ids 中有轴承不在 baselines 的行索引里时报 KeyError，列出这些轴承。"""
    missing = sorted(set(bearing_ids) - set(baselines.index))
    if missing:
        raise KeyError(f"缺少健康基线：{', '.join(missing)}")


def normalize_by_baseline(table: pd.DataFrame, baselines: pd.DataFrame) -> pd.DataFrame:
    """把特征换成相对健康基线的倍数（均值、偏度类特征为差值），其他列不变。

    基线为 0 的特征倍数没有定义，记为 NaN。
    """
    require_baselines(baselines, table["bearing_id"])
    columns = feature_columns(table)
    base = baselines.loc[table["bearing_id"], columns].to_numpy()
    values = table[columns].to_numpy(dtype=np.float64)
    signed = np.array([is_signed_feature(c) for c in columns])
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(base != 0, values / base, np.nan)
    out = table.copy()
    out[columns] = np.where(signed, values - base, ratio)
    return out


def trend_correlation(table: pd.DataFrame, columns: list[str]) -> pd.Series:
    """各特征与寿命进度的 Spearman 相关系数，先在每个轴承内计算再取平均，反映单调退化趋势。"""
    per_bearing = [
        group[columns].corrwith(group["life_progress"], method="spearman")
        for _, group in table.groupby("bearing_id")
    ]
    return pd.concat(per_bearing, axis=1).mean(axis=1)


class FeaturePreprocessor:
    """快照特征 → 模型输入矩阵。

    fit 只应在训练快照上调用，依次：
    1. 去掉训练集上为常数的特征；
    2. 按与寿命进度的 |Spearman 相关| 从大到小排序，贪心保留：与已保留特征的 |Pearson 相关| 都小于
       corr_threshold 时才保留，因此冗余特征中保留退化趋势更强的那个；
    3. 标准化；pca_variance 不为 None 时再做 PCA，保留累计解释方差达到该比例的主成分。

    传入 baselines 时，transform 会先按健康基线归一化（见 normalize_by_baseline、prepare）。
    """

    def __init__(
        self,
        corr_threshold: float = 0.95,
        pca_variance: float | None = 0.95,
        baselines: pd.DataFrame | None = None,
    ):
        self.corr_threshold = corr_threshold
        self.pca_variance = pca_variance
        self.baselines = baselines

    def prepare(self, table: pd.DataFrame, baselines: pd.DataFrame | None = None) -> pd.DataFrame:
        """返回进入筛选前的特征表：启用健康基线归一化时按基线归一化，否则原样返回。

        baselines 用于补充或覆盖拟合时保存的健康基线，例如在线诊断一个新轴承时传入它自己的基线。
        """
        if self.baselines is None:
            if baselines is not None:
                raise ValueError("该预处理器未启用健康基线归一化，不应传入 baselines")
            return table
        return normalize_by_baseline(table, combine_baselines(self.baselines, baselines))

    def fit(self, table: pd.DataFrame) -> "FeaturePreprocessor":
        table = self.prepare(table)
        columns = feature_columns(table)
        values = table[columns]
        if values.isna().any().any():
            bad = values.columns[values.isna().any()].tolist()
            raise ValueError(f"特征含缺失值，无法拟合：{bad}")

        std = values.std(ddof=0)
        self.dropped_constant = std.index[np.isclose(std, 0)].tolist()
        candidates = [c for c in columns if c not in self.dropped_constant]

        self.trend_corr = trend_correlation(table, candidates)
        ordered = self.trend_corr.abs().sort_values(ascending=False, kind="stable").index.tolist()
        corr = values[candidates].corr().abs()
        self.correlation = corr
        self.selected_features: list[str] = []
        self.dropped_correlated: dict[str, str] = {}  # 被去掉的特征 → 与它高度相关且已保留的特征
        for column in ordered:
            redundant_with = next((k for k in self.selected_features if corr.loc[column, k] >= self.corr_threshold), None)
            if redundant_with is None:
                self.selected_features.append(column)
            else:
                self.dropped_correlated[column] = redundant_with

        selected = table[self.selected_features].to_numpy(dtype=np.float64)
        self.scaler = StandardScaler().fit(selected)
        self.pca = None
        if self.pca_variance is not None:
            self.pca = PCA(n_components=self.pca_variance, svd_solver="full").fit(self.scaler.transform(selected))
        return self

    def transform(self, table: pd.DataFrame, baselines: pd.DataFrame | None = None) -> np.ndarray:
        """快照特征表 → 模型输入矩阵；baselines 的含义见 prepare。"""
        missing = [c for c in self.selected_features if c not in table.columns]
        if missing:
            raise KeyError(f"快照特征表缺少预处理器所需的特征：{', '.join(missing)}")
        table = self.prepare(table, baselines)
        x = self.scaler.transform(table[self.selected_features].to_numpy(dtype=np.float64))
        return x if self.pca is None else self.pca.transform(x)

    @property
    def output_names(self) -> list[str]:
        if self.pca is None:
            return list(self.selected_features)
        return [f"pc{i}" for i in range(1, self.pca.n_components_ + 1)]

    @property
    def explained_variance_ratio(self) -> np.ndarray:
        if self.pca is None:
            raise AttributeError("未启用 PCA")
        return self.pca.explained_variance_ratio_

    def summary(self) -> dict:
        """可写成 JSON 的筛选结果。"""
        out = {
            "baseline_normalized": self.baselines is not None,
            "corr_threshold": self.corr_threshold,
            "pca_variance": self.pca_variance,
            "n_input_features": len(self.dropped_constant) + len(self.selected_features) + len(self.dropped_correlated),
            "dropped_constant": self.dropped_constant,
            "dropped_correlated": self.dropped_correlated,
            "selected_features": self.selected_features,
            "trend_corr": {c: round(float(self.trend_corr[c]), 4) for c in self.selected_features},
            "output_names": self.output_names,
        }
        if self.pca is not None:
            out["explained_variance_ratio"] = [round(float(v), 4) for v in self.explained_variance_ratio]
        return out

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: str | Path) -> "FeaturePreprocessor":
        obj = joblib.load(path)
        if not isinstance(obj, FeaturePreprocessor):
            raise TypeError(f"{path} 不是 FeaturePreprocessor")
        return obj
