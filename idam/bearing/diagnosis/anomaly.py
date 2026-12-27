"""异常检测：按健康基线归一化的快照特征 + Isolation Forest，以及触发与复位规则。"""

from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from idam.bearing.folds import fold_model_path
from idam.bearing.preprocessing import normalize_by_baseline

# 默认的异常检测特征：两个通道的幅值（RMS、峰值）、冲击性（峭度）与三个频带能量，即 3.3 节中随退化变化的特征。
# 不用谱熵、波形因子这类比值特征：它们在健康期几乎不变（按健康基线归一化后标准差在 0.02 以下），
# Isolation Forest 会被这些特征上没有诊断意义的微小漂移主导
DEFAULT_FEATURES = tuple(
    f"{channel}_{name}"
    for name in ("rms", "peak", "kurtosis", "band_0_1k_energy", "band_1_3k_energy", "band_3_6k_energy")
    for channel in ("h", "v")
)


def detector_path(model_dir: Path, bearing_id: str) -> Path:
    """诊断 bearing_id 时应加载的异常检测模型：按轴承留一训练时为留出它的那一折，否则为 model.joblib
    （命名与剩余寿命模型相同，见 idam.bearing.folds）。

    Raises:
        FileNotFoundError: 两者都不存在。
    """
    return fold_model_path(model_dir, bearing_id, "异常检测模型", "请先运行 python -m idam.bearing.diagnosis fit")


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


def trigger_transitions(triggered: Sequence[bool]) -> tuple[np.ndarray, np.ndarray]:
    """逐位置的触发与复位标记（布尔数组，与 triggered 等长）。triggered[i] 为第 i 个快照处是否处于触发状态。

    触发：该位置处于触发状态而前一个位置不是；复位：反之。第一个位置之前视为未触发。
    例如 [F, T, T, F, T] → 触发 [F, T, F, F, T]，复位 [F, F, F, T, F]。
    """
    t = np.asarray(triggered, dtype=bool)
    before = np.concatenate([[False], t[:-1]])
    return t & ~before, ~t & before


def true_runs(flags: Sequence[bool]) -> list[tuple[int, int]]:
    """连续为 True 的各段，每段为 (第一个位置, 最后一个位置)，0 起、含两端。例如 [F, T, T, F, T] → [(1, 2), (4, 4)]。"""
    f = np.concatenate([[False], np.asarray(flags, dtype=bool), [False]])
    edges = np.flatnonzero(f[1:] != f[:-1])
    return [(int(lo), int(hi) - 1) for lo, hi in zip(edges[::2], edges[1::2])]


def trigger_starts(flags: Sequence[bool], n_consecutive: int, reset_after_normal: int = 0) -> list[int | None]:
    """逐个位置给出当前触发段的起点（0 起的位置），未触发处为 None。flags[i] 为第 i 个快照是否异常。

    - 触发：未触发时出现连续 n_consecutive 个 True，起点为这一段的第一个位置；
    - 复位：触发后出现连续 reset_after_normal 个 False 时复位（为 0 时从不复位）。复位后要再出现连续 n_consecutive 个
      True 才重新触发，起点为新一段的第一个位置。触发期间少于 reset_after_normal 个的连续 False 不改变起点。

    例如 n_consecutive = 3、reset_after_normal = 2 时，[T, T, T, F, T, F, F, T, T, T] →
    [None, None, 0, 0, 0, 0, None, None, None, 7]。
    """
    if n_consecutive < 1:
        raise ValueError(f"连续异常个数应为正整数，实际为 {n_consecutive}")
    if reset_after_normal < 0:
        raise ValueError(f"复位所需的连续正常个数应为非负整数，实际为 {reset_after_normal}")
    starts: list[int | None] = []
    start, anomalous_run, normal_run = None, 0, 0
    for i, flag in enumerate(flags):
        anomalous_run = anomalous_run + 1 if flag else 0
        if start is None:
            if anomalous_run >= n_consecutive:
                start, normal_run = i - n_consecutive + 1, 0
        else:
            normal_run = 0 if flag else normal_run + 1
            if reset_after_normal and normal_run >= reset_after_normal:
                start = None
        starts.append(start)
    return starts
