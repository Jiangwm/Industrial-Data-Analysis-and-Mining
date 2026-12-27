"""异常检测：按健康基线归一化的快照特征 + Isolation Forest，以及“连续 n 个异常快照”的触发规则。"""

from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from idam.bearing.preprocessing import normalize_by_baseline

# 默认的异常检测特征：两个通道的幅值（RMS、峰值）、冲击性（峭度）与三个频带能量，即 3.3 节中随退化变化的特征。
# 不用谱熵、波形因子这类比值特征：它们在健康期几乎不变（按健康基线归一化后标准差在 0.02 以下），
# Isolation Forest 会被这些特征上没有诊断意义的微小漂移主导
DEFAULT_FEATURES = tuple(
    f"{channel}_{name}"
    for name in ("rms", "peak", "kurtosis", "band_0_1k_energy", "band_1_3k_energy", "band_3_6k_energy")
    for channel in ("h", "v")
)
SINGLE_MODEL_FILE = "model.joblib"


def model_file(held_out: str | None) -> str:
    """按轴承留一时第 held_out 折的模型文件名，与剩余寿命模型（idam.bearing.train_rul）的命名相同。"""
    return SINGLE_MODEL_FILE if held_out is None else f"model_{held_out}.joblib"


def detector_path(model_dir: Path, bearing_id: str) -> Path:
    """诊断 bearing_id 时应加载的异常检测模型：按轴承留一训练时为留出它的那一折，否则为 model.joblib。

    Raises:
        FileNotFoundError: 两者都不存在。
    """
    for path in (model_dir / model_file(bearing_id), model_dir / SINGLE_MODEL_FILE):
        if path.exists():
            return path
    raise FileNotFoundError(
        f"{model_dir} 中没有可用于 {bearing_id} 的异常检测模型（{model_file(bearing_id)} 或 {SINGLE_MODEL_FILE}），"
        "请先运行 python -m idam.bearing.diagnosis fit"
    )


class AnomalyDetector:
    """快照特征表 → 异常分数（越大越异常）。

    fit 只应传入训练轴承前 10% 寿命进度的快照（即计算健康基线所用的快照）。特征先按各轴承的健康基线归一化
    （normalize_by_baseline：幅值类为倍数，均值、偏度类为差值）。异常分数取 Isolation Forest 的 −score_samples，
    即 2^(−平均路径长度 / c(n))，取值 (0, 1]，越容易被孤立越接近 1。阈值为训练快照异常分数的 threshold_quantile
    分位数，分数严格大于阈值的快照判为异常。
    """

    def __init__(
        self, features: Sequence[str] = DEFAULT_FEATURES, threshold_quantile: float = 0.99,
        n_estimators: int = 200, random_state: int | None = 42,
    ):
        if not features:
            raise ValueError("异常检测特征不能为空")
        if not 0 < threshold_quantile <= 1:
            raise ValueError(f"阈值分位数应在 (0, 1] 内，实际为 {threshold_quantile}")
        self.features = tuple(features)
        self.threshold_quantile = float(threshold_quantile)
        self.n_estimators = int(n_estimators)
        self.random_state = random_state

    def _inputs(self, table: pd.DataFrame, baselines: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.features if c not in table.columns]
        if missing:
            raise KeyError(f"快照特征表缺少异常检测所需的特征：{', '.join(missing)}")
        normalized = normalize_by_baseline(table[["bearing_id", *self.features]], baselines)
        x = normalized[list(self.features)].to_numpy(dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError("归一化后的特征含 NaN 或无穷大（健康基线中有为 0 的特征），无法计算异常分数")
        return x

    def fit(self, table: pd.DataFrame, baselines: pd.DataFrame) -> "AnomalyDetector":
        x = self._inputs(table, baselines)
        self.model = IsolationForest(n_estimators=self.n_estimators, random_state=self.random_state).fit(x)
        scores = -self.model.score_samples(x)
        self.threshold = float(np.quantile(scores, self.threshold_quantile))
        self.train_bearings = tuple(sorted(set(table["bearing_id"])))
        self.n_train = int(len(table))
        self.train_score_range = (float(scores.min()), float(scores.max()))
        return self

    def score(self, table: pd.DataFrame, baselines: pd.DataFrame) -> np.ndarray:
        """每个快照的异常分数，与 table 同序。baselines 须含 table 中各轴承的健康基线。"""
        return -self.model.score_samples(self._inputs(table, baselines))

    def summary(self) -> dict:
        """可写成 JSON 的训练信息。"""
        return {
            "features": list(self.features),
            "threshold_quantile": self.threshold_quantile,
            "n_estimators": self.n_estimators,
            "random_state": self.random_state,
            "train_bearings": list(self.train_bearings),
            "n_train": self.n_train,
            "train_score_range": list(self.train_score_range),
            "threshold": self.threshold,
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: str | Path) -> "AnomalyDetector":
        obj = joblib.load(path)
        if not isinstance(obj, AnomalyDetector):
            raise TypeError(f"{path} 不是 AnomalyDetector")
        return obj


def consecutive_counts(flags: Sequence[bool]) -> np.ndarray:
    """每个位置为止连续为 True 的个数，如 [T, T, F, T] → [1, 2, 0, 1]。"""
    counts = np.zeros(len(flags), dtype=int)
    run = 0
    for i, flag in enumerate(flags):
        run = run + 1 if flag else 0
        counts[i] = run
    return counts


def trigger_start(flags: Sequence[bool], n_consecutive: int) -> int | None:
    """第一段连续 n_consecutive 个 True 的起点（0 起的位置）；没有这样的段时返回 None。

    只看第一段：触发后保持（latched），之后的正常或新的异常段都不改变起点。
    """
    if n_consecutive < 1:
        raise ValueError(f"连续异常个数应为正整数，实际为 {n_consecutive}")
    hits = np.flatnonzero(consecutive_counts(flags) >= n_consecutive)
    return None if len(hits) == 0 else int(hits[0]) - n_consecutive + 1
