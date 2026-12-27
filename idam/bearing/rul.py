"""轴承剩余寿命预测：预处理器 + 随机森林 / GBR 回归，可保存、可加载。

模型预测归一化剩余寿命 ŷ = 剩余寿命 / 总寿命。在线轴承的总寿命未知，所以按 ŷ/(1−ŷ)·Pₜ
换算为分钟，Pₜ 为已运行时间（分钟，等于快照序号）：剩余 / 总 = ŷ，已运行 / 总 = 1−ŷ，
两式相除得 剩余 = ŷ/(1−ŷ)·已运行。
"""

from collections.abc import Callable, Sequence
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin, clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

from idam.bearing.preprocessing import FeaturePreprocessor

RUL_NORM_MAX = 0.99  # ŷ 的截断上限：ŷ → 1 时换算公式的分母趋于 0，运行初期的小误差会被放大
DEFAULT_QUANTILES = (0.1, 0.9)  # 剩余寿命区间的下、上分位数
PHM_LATE_SCALE = 10.0   # 预测剩余寿命长于真实值（滞后）时的指数尺度（分钟）
PHM_EARLY_SCALE = 13.0  # 预测短于真实值（提前）时的指数尺度（分钟）


def rul_minutes(y_hat: np.ndarray, elapsed_min: np.ndarray) -> np.ndarray:
    """归一化剩余寿命预测值 → 剩余寿命（分钟）：ŷ 截断到 [0, 0.99] 后按 ŷ/(1−ŷ)·Pₜ 计算。"""
    y = np.clip(np.asarray(y_hat, dtype=np.float64), 0.0, RUL_NORM_MAX)
    return y / (1.0 - y) * np.asarray(elapsed_min, dtype=np.float64)


def phm_score(true_min: np.ndarray, pred_min: np.ndarray) -> float:
    """PHM Score 的逐快照平均（越小越好），d = 预测 − 真实（分钟）。

    d ≥ 0 为滞后预测（高估剩余寿命，可能来不及检修），惩罚 e^(d/10) − 1；
    d < 0 为提前预测，惩罚 e^(−d/13) − 1。同样大小的误差，滞后惩罚更重。
    """
    d = np.asarray(pred_min, dtype=np.float64) - np.asarray(true_min, dtype=np.float64)
    return float(np.where(d >= 0, np.expm1(d / PHM_LATE_SCALE), np.expm1(-d / PHM_EARLY_SCALE)).mean())


def interval_label(interval: Sequence[float]) -> str:
    """(0.55, 0.7) → "55%~70%"。"""
    lo, hi = interval
    return f"{lo * 100:g}%~{hi * 100:g}%"


def rmse(pred, true) -> float:
    """均方根误差，按 float64 计算。"""
    return float(np.sqrt(np.mean((np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)) ** 2)))


def _point_metrics(part: pd.DataFrame) -> dict:
    true, pred = part["rul_min"].to_numpy(dtype=np.float64), part["rul_pred_min"].to_numpy(dtype=np.float64)
    err = pred - true
    out = {
        "n": int(len(err)),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),  # 平均（预测 − 真实）：正为整体滞后，负为整体提前
        "phm_score": phm_score(true, pred),
    }
    if {"rul_lower_min", "rul_upper_min"} <= set(part.columns):
        inside = (part["rul_lower_min"] <= part["rul_min"]) & (part["rul_min"] <= part["rul_upper_min"])
        out["interval_coverage"] = float(inside.mean())
    return out


def rul_metrics(predictions: pd.DataFrame, intervals: Sequence[Sequence[float]]) -> dict:
    """在每个寿命进度区间 (lo, hi] 上计算 RMSE、MAE、平均偏差 bias（分钟）与 PHM Score，并给出分轴承的同样指标。

    predictions 需含 bearing_id、life_progress、rul_min（真实）、rul_pred_min（预测）；
    另含 rul_lower_min、rul_upper_min 时，加算真实值落在预测区间内的比例 interval_coverage。
    返回 {"55%~70%": {n, rmse, mae, phm_score, ..., per_bearing: {bearing_id: {...}}}, ...}。
    """
    result = {}
    for lo, hi in intervals:
        part = predictions[(predictions["life_progress"] > lo) & (predictions["life_progress"] <= hi)]
        if part.empty:
            raise ValueError(f"寿命进度区间 {interval_label((lo, hi))} 内没有预测")
        entry = _point_metrics(part)
        entry["per_bearing"] = {b: _point_metrics(g) for b, g in part.groupby("bearing_id")}
        result[interval_label((lo, hi))] = entry
    return result


def _random_forest(params: dict) -> RegressorMixin:
    # 参数读自 configs/bearing.toml 的 [rul.random_forest]
    return RandomForestRegressor(**({"n_jobs": -1} | params))


def _gbr(params: dict) -> RegressorMixin:
    return GradientBoostingRegressor(**params)


_BUILDERS: dict[str, Callable[[dict], RegressorMixin]] = {"random_forest": _random_forest, "gbr": _gbr}
MODELS = tuple(_BUILDERS)


class RulPredictor:
    """快照特征表 → 剩余寿命点估计与区间（分钟）。预处理器（含健康基线）与回归模型一起保存。

    区间的分位数由 quantiles 给定：随机森林取各棵树预测的分位数；GBR 没有可比较的单棵树，
    另训练两个同参数、分位数损失（loss="quantile"）的 GBR 作为下界与上界。
    """

    def __init__(
        self, model_name: str, preprocessor: FeaturePreprocessor, model: RegressorMixin,
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
    ):
        lo, hi = quantiles
        if not 0 <= lo < hi <= 1:
            raise ValueError(f"区间分位数应满足 0 <= lo < hi <= 1，实际为 {quantiles}")
        self.model_name = model_name
        self.preprocessor = preprocessor
        self.model = model
        self.quantiles = (float(lo), float(hi))
        self.bound_models: tuple[RegressorMixin, RegressorMixin] | None = None  # 仅 GBR

    @classmethod
    def create(
        cls, model_name: str, preprocessor: FeaturePreprocessor, params: dict,
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
    ) -> "RulPredictor":
        try:
            builder = _BUILDERS[model_name]
        except KeyError:
            raise KeyError(f"未知的回归模型 {model_name!r}，可选：{', '.join(MODELS)}") from None
        return cls(model_name, preprocessor, builder(dict(params)), quantiles)

    def fit(self, table: pd.DataFrame) -> "RulPredictor":
        """table 为训练快照特征表，标签取 rul_norm 列。预处理器须已拟合。"""
        x, y = self.preprocessor.transform(table), table["rul_norm"].to_numpy(dtype=np.float64)
        self.model.fit(x, y)
        if isinstance(self.model, GradientBoostingRegressor):
            self.bound_models = tuple(
                clone(self.model).set_params(loss="quantile", alpha=q).fit(x, y) for q in self.quantiles
            )
        return self

    def predict_norm(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """模型输入矩阵 → (点估计, 下界, 上界)，均为未截断的归一化剩余寿命。"""
        point = self.model.predict(x)
        if self.bound_models is not None:
            lower, upper = (m.predict(x) for m in self.bound_models)
        else:
            per_tree = np.stack([tree.predict(x) for tree in self.model.estimators_])
            lower, upper = np.quantile(per_tree, self.quantiles, axis=0)
        # 分位数模型与点估计各自拟合，个别点会交叉，这里保证 下界 ≤ 点估计 ≤ 上界
        return point, np.minimum(lower, point), np.maximum(upper, point)

    def predict(self, table: pd.DataFrame, baselines: pd.DataFrame | None = None) -> pd.DataFrame:
        """返回与 table 同行的 DataFrame：rul_norm_pred（截断到 [0, 0.99]）、rul_pred_min、
        rul_lower_min、rul_upper_min（分钟）。

        table 的 snapshot_index 列作为已运行时间 Pₜ（分钟）。baselines 的含义见 FeaturePreprocessor.prepare。
        """
        if "snapshot_index" not in table.columns:
            raise KeyError("快照特征表缺少 snapshot_index 列，无法得到已运行时间 Pₜ")
        point, lower, upper = self.predict_norm(self.preprocessor.transform(table, baselines))
        elapsed = table["snapshot_index"].to_numpy()
        return pd.DataFrame({
            "rul_norm_pred": np.clip(point, 0.0, RUL_NORM_MAX),
            "rul_pred_min": rul_minutes(point, elapsed),
            "rul_lower_min": rul_minutes(lower, elapsed),
            "rul_upper_min": rul_minutes(upper, elapsed),
        }, index=table.index)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: str | Path) -> "RulPredictor":
        obj = joblib.load(path)
        if not isinstance(obj, RulPredictor):
            raise TypeError(f"{path} 不是 RulPredictor")
        return obj
