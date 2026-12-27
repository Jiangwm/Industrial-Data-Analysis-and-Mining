"""轴承诊断服务（测试切入点 S2）：给定轴承编号和当前快照序号，返回诊断报告的全部数据字段，不涉及大模型。

流程（每个快照只读取一次，特征、包络谱峰值、命中的故障特征频率与异常分数按轴承缓存）：
1. 读取快照，提取两通道特征（与快照特征表相同）和包络谱在故障特征频率附近的峰值；
2. Isolation Forest 给出异常分数，大于阈值判为异常；
3. 出现连续 n_consecutive（默认 3）个异常快照时触发预测，异常起始快照序号为这一段的第一个快照；
   触发后出现连续 reset_after_normal（默认 5）个正常快照时复位，之后要重新出现连续 n_consecutive 个异常快照才再次触发；
4. 已触发时才调用失效部位分类器和剩余寿命回归器（用当前快照），风险等级按 RiskRules 确定。

模型通过 ModelLoader 获得，默认的 ResultsModelLoader 从结果目录加载，测试中可注入假模型。
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import joblib
import numpy as np
import pandas as pd

from idam.bearing.dataset import load_snapshot, snapshot_features
from idam.bearing.diagnosis.anomaly import AnomalyDetector, consecutive_counts, detector_path, trigger_starts
from idam.bearing.diagnosis.evidence import (
    EnvelopeSettings,
    FaultFrequencyMatch,
    FaultFrequencyPeak,
    FeatureChange,
    fault_frequency_peaks,
    feature_changes,
    match_fault_frequencies,
)
from idam.bearing.fit_preprocessor import output_paths
from idam.bearing.metadata import FAILURE_LOCATIONS, Bearing, bearing_fault_frequencies, get_bearing
from idam.bearing.preprocessing import require_baselines
from idam.config import load_config, project_path

DEFAULT_CONFIG = "configs/bearing.toml"
DEFAULT_KEY_FEATURES = ("h_rms", "v_rms", "h_peak", "v_peak", "h_kurtosis", "v_kurtosis")
DETECTOR_DIRNAME = "anomaly_detector"

RISK_LEVEL_ZH = {"low": "低", "medium": "中", "high": "高"}

# 诊断报告字段的中文名，供渲染报告或提示大模型；失效部位取值的中文名见 idam.bearing.metadata.FAILURE_LOCATION_ZH
FIELD_LABELS_ZH = {
    "bearing_id": "轴承编号",
    "condition": "工况",
    "snapshot_index": "快照序号",
    "life_progress": "寿命进度",
    "is_anomalous": "当前快照是否异常",
    "anomaly_score": "异常分数",
    "anomaly_threshold": "异常阈值",
    "consecutive_anomalies": "截至当前的连续异常快照数",
    "triggered": "是否已触发预测",
    "anomaly_start_index": "异常起始快照序号",
    "anomaly_duration_min": "异常持续时间（分钟）",
    "failure_location": "失效部位",
    "failure_location_confidence": "失效部位置信度",
    "failure_location_probabilities": "各失效部位概率",
    "rul_norm_pred": "归一化剩余寿命",
    "rul_pred_min": "剩余寿命估计（分钟）",
    "rul_lower_min": "剩余寿命区间下限（分钟）",
    "rul_upper_min": "剩余寿命区间上限（分钟）",
    "key_feature_changes": "关键特征相对健康基线的倍数",
    "matched_fault_frequencies": "命中的故障特征频率",
    "risk_level": "风险等级",
}


def diagnosis_dir(results_dir: Path, split: str) -> Path:
    """诊断服务的结果目录 <results_dir>/diagnosis/<split>/。"""
    return Path(results_dir) / "diagnosis" / split


# ---------- 风险等级 ----------


@dataclass(frozen=True)
class RiskRules:
    """风险等级规则，取自 [diagnosis.risk]。未触发为低；已触发时满足任一条件为高，否则为中。"""

    high_rul_norm: float = 0.10   # 预测的归一化剩余寿命不高于此值
    high_duration_min: int = 30   # 异常持续时间（自异常起始快照起，含两端，分钟）不短于此值


def risk_level(triggered: bool, rul_norm: float | None, duration_min: int | None, rules: RiskRules = RiskRules()) -> str:
    """返回 "low" / "medium" / "high"（中文名见 RISK_LEVEL_ZH）。"""
    if not triggered:
        return "low"
    near_end = rul_norm is not None and rul_norm <= rules.high_rul_norm
    long_lasting = duration_min is not None and duration_min >= rules.high_duration_min
    return "high" if near_end or long_lasting else "medium"


@dataclass(frozen=True)
class DiagnosisSettings:
    n_consecutive: int = 3
    reset_after_normal: int = 5   # 触发后连续多少个正常快照复位；0 表示从不复位
    key_features: tuple[str, ...] = DEFAULT_KEY_FEATURES
    risk: RiskRules = RiskRules()
    envelope: EnvelopeSettings = EnvelopeSettings()

    def __post_init__(self):
        if self.n_consecutive < 1:
            raise ValueError(f"n_consecutive 应为正整数，实际为 {self.n_consecutive}")
        if self.reset_after_normal < 0:
            raise ValueError(f"reset_after_normal 应为非负整数，实际为 {self.reset_after_normal}")

    @classmethod
    def from_config(cls, section: Mapping) -> "DiagnosisSettings":
        """section 为配置文件的 [diagnosis]，未给出的项取默认值。"""
        default = cls()
        return cls(
            n_consecutive=int(section.get("n_consecutive", default.n_consecutive)),
            reset_after_normal=int(section.get("reset_after_normal", default.reset_after_normal)),
            key_features=tuple(section.get("key_features", default.key_features)),
            risk=RiskRules(**section.get("risk", {})),
            envelope=EnvelopeSettings(**section.get("envelope", {})),
        )


# ---------- 返回结构 ----------


@dataclass(frozen=True)
class DiagnosisReport:
    """诊断报告的数据部分。未触发时 failure_location* 与 rul_* 为 None。to_dict() 可直接写成 JSON。"""

    bearing_id: str
    condition: str
    snapshot_index: int
    life_progress: float                       # 回放中已知总寿命，0~1
    is_anomalous: bool                         # 当前快照的异常分数是否大于阈值
    anomaly_score: float
    anomaly_threshold: float
    consecutive_anomalies: int                 # 以当前快照结尾的连续异常快照数
    triggered: bool                            # 是否已触发失效部位与剩余寿命预测（连续 reset_after_normal 个正常快照后复位）
    anomaly_start_index: int | None            # 当前这次触发的那一段连续异常的第一个快照（复位后重新触发时为新的一段）
    anomaly_duration_min: int | None           # snapshot_index − anomaly_start_index + 1（每分钟一个快照）
    failure_location: str | None               # outer_race / inner_race / cage / compound
    failure_location_confidence: float | None
    failure_location_probabilities: dict[str, float] | None
    rul_norm_pred: float | None                # 归一化剩余寿命预测，截断到 [0, 0.99]
    rul_pred_min: float | None                 # 剩余寿命估计，ŷ/(1−ŷ)·Pₜ（分钟）
    rul_lower_min: float | None
    rul_upper_min: float | None
    key_feature_changes: dict[str, float | None]  # 特征 → 相对健康基线的倍数（均值、偏度类为差值）
    matched_fault_frequencies: dict[str, FaultFrequencyMatch]
    risk_level: str                            # low / medium / high

    def to_dict(self) -> dict:
        return asdict(self)


REPORT_FIELDS = tuple(DiagnosisReport.__dataclass_fields__)


@dataclass(frozen=True)
class SnapshotEvidence:
    """一个快照的诊断依据：特征相对健康基线的变化，以及各故障特征频率 1~harmonics 倍频处的包络谱峰值。"""

    bearing_id: str
    snapshot_index: int
    life_progress: float
    feature_changes: list[FeatureChange]
    fault_frequency_peaks: list[FaultFrequencyPeak]
    matched_fault_frequencies: dict[str, FaultFrequencyMatch]
    min_peak_ratio: float
    tolerance_hz: float
    rel_tolerance: float

    def to_dict(self) -> dict:
        return asdict(self)


# ---------- 模型加载 ----------


class SnapshotModel(Protocol):
    """失效部位分类器或剩余寿命回归器：快照特征表（同一轴承、按快照序号递增）→ 与之同索引的预测表。

    分类器输出 failure_location、confidence、prob_<失效部位>；回归器输出 rul_norm_pred、rul_pred_min、
    rul_lower_min、rul_upper_min。有 seq_len 属性的模型（RNN / LSTM）会收到最近 seq_len 个快照。
    """

    def predict(self, table: pd.DataFrame, baselines: pd.DataFrame | None = None) -> pd.DataFrame: ...


class AnomalyScorer(Protocol):
    threshold: float

    def score(self, table: pd.DataFrame, baselines: pd.DataFrame) -> np.ndarray: ...


class ModelLoader(Protocol):
    """诊断服务需要的模型与健康基线。测试中可换成返回假模型的实现。"""

    def baselines(self) -> pd.DataFrame:
        """健康基线，行索引为 bearing_id，列为特征。"""
        ...

    def anomaly_detector(self, bearing_id: str) -> AnomalyScorer:
        """诊断 bearing_id 时用的异常检测模型（没有用该轴承训练）。"""
        ...

    def classifier(self) -> SnapshotModel: ...

    def rul_predictor(self, bearing_id: str) -> SnapshotModel:
        """诊断 bearing_id 时用的剩余寿命模型（没有用该轴承训练）。"""
        ...


def _require_predict(obj, path: Path):
    if not callable(getattr(obj, "predict", None)):
        raise TypeError(f"{path} 中的对象没有 predict 方法")
    return obj


class ResultsModelLoader:
    """从结果目录加载模型，每个模型只加载一次：

    - 健康基线：<results_dir>/health_baselines_<split>.csv（idam.bearing.fit_preprocessor）
    - 异常检测：<results_dir>/diagnosis/<split>/anomaly_detector/，按轴承留一时取留出该轴承的那一折
    - 失效部位分类器：<results_dir>/cls/<split>/<classifier>/model.joblib，须以快照特征表为输入
    - 剩余寿命回归器：<results_dir>/rul/<split>/<rul_model>/，用 predictor_path 取没见过该轴承的那一折
    """

    def __init__(self, results_dir: str | Path, split: str, classifier: str = "svm", rul_model: str = "random_forest"):
        if classifier == "cnn1d":
            raise ValueError("cnn1d 以原始波形为输入，诊断服务只支持以快照特征表为输入的分类器（random_forest、svm、rnn、lstm）")
        self.results_dir = Path(results_dir)
        self.split = split
        self.classifier_name = classifier
        self.rul_model_name = rul_model
        self._baselines: pd.DataFrame | None = None
        self._classifier = None
        self._rul: dict[Path, object] = {}
        self._detectors: dict[Path, AnomalyDetector] = {}

    @classmethod
    def from_config(cls, config: Mapping, split: str | None = None) -> "ResultsModelLoader":
        section = config.get("diagnosis", {})
        return cls(
            project_path(config["results_dir"]), split or config["split"],
            section.get("classifier", "svm"), section.get("rul_model", "random_forest"),
        )

    def baselines(self) -> pd.DataFrame:
        if self._baselines is None:
            path = output_paths(self.results_dir, self.split)["baselines"]
            if not path.exists():
                raise FileNotFoundError(f"缺少健康基线 {path}，请先运行 python -m idam.bearing.fit_preprocessor")
            self._baselines = pd.read_csv(path, index_col=0)
        return self._baselines

    def anomaly_detector(self, bearing_id: str) -> AnomalyDetector:
        path = detector_path(diagnosis_dir(self.results_dir, self.split) / DETECTOR_DIRNAME, bearing_id)
        if path not in self._detectors:
            self._detectors[path] = AnomalyDetector.load(path)
        return self._detectors[path]

    def classifier(self) -> SnapshotModel:
        if self._classifier is None:
            path = self.results_dir / "cls" / self.split / self.classifier_name / "model.joblib"
            if not path.exists():
                raise FileNotFoundError(
                    f"缺少失效部位分类器 {path}，请先运行 python -m idam.bearing.train_classifier（rnn、lstm 为 train_rnn）"
                )
            self._classifier = _require_predict(joblib.load(path), path)
        return self._classifier

    def rul_predictor(self, bearing_id: str) -> SnapshotModel:
        # 推迟导入：train_rul 在导入时把 matplotlib 切换到 Agg 后端
        from idam.bearing.train_rul import predictor_path

        path = predictor_path(self.results_dir / "rul" / self.split / self.rul_model_name, bearing_id)
        if path not in self._rul:
            self._rul[path] = _require_predict(joblib.load(path), path)
        return self._rul[path]


# ---------- 服务 ----------


@dataclass
class _BearingHistory:
    """一个轴承已读取的快照（快照 1 ~ len(rows)）及其特征、包络谱峰值、命中的故障特征频率、异常分数与触发后的预测。"""

    bearing: Bearing
    detector: AnomalyScorer
    baseline: pd.DataFrame  # 只含该轴承一行的健康基线
    fault_freqs: dict[str, float]
    rows: list[dict] = field(default_factory=list)
    peaks: list[list[FaultFrequencyPeak]] = field(default_factory=list)
    matches: list[dict[str, FaultFrequencyMatch]] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    predictions: dict[int, tuple[pd.Series, pd.Series]] = field(default_factory=dict)


@dataclass(frozen=True)
class _AnomalyTrace:
    """快照 1 ~ k 的异常检测结果，每个数组第 i 项对应第 i + 1 个快照。"""

    scores: np.ndarray
    threshold: float
    is_anomalous: np.ndarray                 # scores > threshold
    consecutive: np.ndarray                  # 以该快照结尾的连续异常快照数
    trigger_starts: list[int | None]         # 该快照处当前触发段的起点（0 起的位置），未触发为 None


class DiagnosisService:
    """诊断一个轴承截至某个快照的状态。同一轴承的快照按需顺序读取并缓存，回放时每个快照只读一次。

    对外接口（供诊断智能体的工具调用）：
    - diagnose(bearing_id, snapshot_index) → DiagnosisReport
    - anomaly_curve(bearing_id, snapshot_index) → 快照 1 ~ snapshot_index 的异常分数曲线
    - evidence(bearing_id, snapshot_index) → SnapshotEvidence（特征与包络谱依据）
    结果只取决于快照 1 ~ snapshot_index，与之前是否查询过更晚的快照无关。
    """

    def __init__(self, data_root: str | Path, loader: ModelLoader, settings: DiagnosisSettings = DiagnosisSettings()):
        self.data_root = Path(data_root)
        self.loader = loader
        self.settings = settings
        self._cache: dict[str, _BearingHistory] = {}

    @classmethod
    def from_config(cls, config: str | Path | Mapping = DEFAULT_CONFIG, split: str | None = None) -> "DiagnosisService":
        """按配置文件（路径或已读取的 dict）的 data_root、results_dir、split 与 [diagnosis] 构造；split 覆盖配置。"""
        if not isinstance(config, Mapping):
            config = load_config(config)
        settings = DiagnosisSettings.from_config(config.get("diagnosis", {}))
        return cls(project_path(config["data_root"]), ResultsModelLoader.from_config(config, split), settings)

    def _history(self, bearing_id: str, snapshot_index: int) -> _BearingHistory:
        bearing = get_bearing(bearing_id)
        if not 1 <= snapshot_index <= bearing.lifetime_min:
            raise ValueError(f"{bearing_id} 的快照序号应在 1 ~ {bearing.lifetime_min} 之间，实际为 {snapshot_index}")
        history = self._cache.get(bearing_id)
        if history is None:
            baselines = self.loader.baselines()
            require_baselines(baselines, [bearing_id])
            history = _BearingHistory(
                bearing, self.loader.anomaly_detector(bearing_id), baselines.loc[[bearing_id]],
                bearing_fault_frequencies(bearing_id),
            )
            self._cache[bearing_id] = history
        if len(history.rows) < snapshot_index:
            self._extend(history, snapshot_index)
        return history

    def _extend(self, history: _BearingHistory, snapshot_index: int) -> None:
        bearing = history.bearing
        envelope = self.settings.envelope
        rows, peaks = [], []
        for i in range(len(history.rows) + 1, snapshot_index + 1):
            signal = load_snapshot(self.data_root, bearing.bearing_id, i)
            rows.append({
                "bearing_id": bearing.bearing_id, "condition": bearing.condition,
                "snapshot_index": i, "life_progress": i / bearing.lifetime_min,
            } | snapshot_features(signal))
            peaks.append(fault_frequency_peaks(signal, history.fault_freqs, settings=envelope))
        scores = history.detector.score(pd.DataFrame(rows), history.baseline)
        history.rows.extend(rows)
        history.peaks.extend(peaks)
        history.matches.extend(match_fault_frequencies(p, envelope.min_peak_ratio) for p in peaks)
        history.scores.extend(float(s) for s in scores)

    def _anomaly_trace(self, history: _BearingHistory, snapshot_index: int) -> _AnomalyTrace:
        """快照 1 ~ snapshot_index 的异常分数、异常判定、连续异常计数与触发状态。"""
        scores = np.asarray(history.scores[:snapshot_index], dtype=np.float64)
        threshold = float(history.detector.threshold)
        is_anomalous = scores > threshold
        return _AnomalyTrace(
            scores, threshold, is_anomalous, consecutive_counts(is_anomalous),
            trigger_starts(is_anomalous, self.settings.n_consecutive, self.settings.reset_after_normal),
        )

    def _predict(self, history: _BearingHistory, snapshot_index: int) -> tuple[pd.Series, pd.Series]:
        """当前快照的失效部位与剩余寿命预测（缓存）。"""
        if snapshot_index not in history.predictions:
            bearing_id = history.bearing.bearing_id
            classifier, predictor = self.loader.classifier(), self.loader.rul_predictor(bearing_id)
            n_rows = max(getattr(classifier, "seq_len", 1), getattr(predictor, "seq_len", 1))
            table = pd.DataFrame(history.rows[max(0, snapshot_index - n_rows): snapshot_index])
            last = table.index[-1]
            history.predictions[snapshot_index] = (
                classifier.predict(table, history.baseline).loc[last],
                predictor.predict(table, history.baseline).loc[last],
            )
        return history.predictions[snapshot_index]

    def diagnose(self, bearing_id: str, snapshot_index: int) -> DiagnosisReport:
        """诊断 bearing_id 截至第 snapshot_index 个快照的状态。

        Raises:
            KeyError: 未知的轴承编号，或缺少该轴承的健康基线。
            ValueError: 快照序号超出 1 ~ 总寿命。
            FileNotFoundError: 缺少快照文件或模型。
        """
        history = self._history(bearing_id, snapshot_index)
        trace = self._anomaly_trace(history, snapshot_index)
        start = trace.trigger_starts[-1]
        triggered = start is not None
        start_index = start + 1 if triggered else None
        duration = snapshot_index - start_index + 1 if triggered else None

        location = probabilities = confidence = None
        rul = {}
        if triggered:
            pred_location, pred_rul = self._predict(history, snapshot_index)
            location = str(pred_location["failure_location"])
            confidence = float(pred_location["confidence"])
            probabilities = {c: float(pred_location[f"prob_{c}"]) for c in FAILURE_LOCATIONS if f"prob_{c}" in pred_location}
            rul = {c: float(pred_rul[c]) for c in ("rul_norm_pred", "rul_pred_min", "rul_lower_min", "rul_upper_min")}

        row = history.rows[snapshot_index - 1]
        changes = feature_changes(row, bearing_id, history.baseline, self.settings.key_features)
        return DiagnosisReport(
            bearing_id=bearing_id,
            condition=history.bearing.condition,
            snapshot_index=int(snapshot_index),
            life_progress=float(row["life_progress"]),
            is_anomalous=bool(trace.is_anomalous[-1]),
            anomaly_score=float(trace.scores[-1]),
            anomaly_threshold=trace.threshold,
            consecutive_anomalies=int(trace.consecutive[-1]),
            triggered=triggered,
            anomaly_start_index=start_index,
            anomaly_duration_min=duration,
            failure_location=location,
            failure_location_confidence=confidence,
            failure_location_probabilities=probabilities,
            rul_norm_pred=rul.get("rul_norm_pred"),
            rul_pred_min=rul.get("rul_pred_min"),
            rul_lower_min=rul.get("rul_lower_min"),
            rul_upper_min=rul.get("rul_upper_min"),
            key_feature_changes={c.feature: c.change for c in changes},
            matched_fault_frequencies=dict(history.matches[snapshot_index - 1]),
            risk_level=risk_level(triggered, rul.get("rul_norm_pred"), duration, self.settings.risk),
        )

    def anomaly_curve(self, bearing_id: str, snapshot_index: int) -> pd.DataFrame:
        """快照 1 ~ snapshot_index 每个快照一行：snapshot_index、life_progress、anomaly_score、anomaly_threshold、
        is_anomalous、consecutive_anomalies、triggered（该快照处是否处于触发状态，与 diagnose 的 triggered 相同）。"""
        history = self._history(bearing_id, snapshot_index)
        trace = self._anomaly_trace(history, snapshot_index)
        index = np.arange(1, snapshot_index + 1)
        return pd.DataFrame({
            "snapshot_index": index,
            "life_progress": index / history.bearing.lifetime_min,
            "anomaly_score": trace.scores,
            "anomaly_threshold": trace.threshold,
            "is_anomalous": trace.is_anomalous,
            "consecutive_anomalies": trace.consecutive,
            "triggered": np.array([s is not None for s in trace.trigger_starts], dtype=bool),
        })

    def evidence(self, bearing_id: str, snapshot_index: int) -> SnapshotEvidence:
        """第 snapshot_index 个快照的诊断依据，特征为 [diagnosis] key_features。"""
        history = self._history(bearing_id, snapshot_index)
        row = history.rows[snapshot_index - 1]
        envelope = self.settings.envelope
        return SnapshotEvidence(
            bearing_id=bearing_id,
            snapshot_index=int(snapshot_index),
            life_progress=float(row["life_progress"]),
            feature_changes=feature_changes(row, bearing_id, history.baseline, self.settings.key_features),
            fault_frequency_peaks=list(history.peaks[snapshot_index - 1]),
            matched_fault_frequencies=dict(history.matches[snapshot_index - 1]),
            min_peak_ratio=envelope.min_peak_ratio,
            tolerance_hz=envelope.tolerance_hz,
            rel_tolerance=envelope.rel_tolerance,
        )
