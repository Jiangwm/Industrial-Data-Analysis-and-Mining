"""轴承诊断服务（测试切入点 S2）：异常检测、触发与复位规则、诊断依据与诊断报告，不涉及大模型。

诊断智能体使用的接口：
    service = DiagnosisService.from_config("configs/bearing.toml")
    service.diagnose("Bearing1_3", 100).to_dict()       # 诊断报告的全部数据字段
    service.anomaly_curve("Bearing1_3", 100)            # 快照 1~100 的异常分数曲线
    service.evidence("Bearing1_3", 100).to_dict()       # 第 100 个快照的特征与包络谱依据
命令行见 idam.bearing.diagnosis.cli（python -m idam.bearing.diagnosis fit / replay）。
"""

from idam.bearing.diagnosis.anomaly import (
    DEFAULT_FEATURES,
    AnomalyDetector,
    consecutive_counts,
    detector_path,
    trigger_starts,
    trigger_transitions,
    true_runs,
)
from idam.bearing.diagnosis.evidence import (
    EnvelopeSettings,
    FaultFrequencyMatch,
    FaultFrequencyPeak,
    FeatureChange,
    fault_frequency_peaks,
    feature_changes,
    match_fault_frequencies,
)
from idam.bearing.diagnosis.service import (
    DEFAULT_KEY_FEATURES,
    FIELD_LABELS_ZH,
    REPORT_FIELDS,
    RISK_LEVEL_ZH,
    AnomalyScorer,
    DiagnosisReport,
    DiagnosisService,
    DiagnosisSettings,
    ModelLoader,
    ResultsModelLoader,
    RiskRules,
    SnapshotEvidence,
    SnapshotModel,
    diagnosis_dir,
    risk_level,
)

__all__ = [
    "DEFAULT_FEATURES", "AnomalyDetector", "consecutive_counts", "detector_path", "trigger_starts",
    "trigger_transitions", "true_runs",
    "EnvelopeSettings", "FaultFrequencyMatch", "FaultFrequencyPeak", "FeatureChange",
    "fault_frequency_peaks", "feature_changes", "match_fault_frequencies",
    "DEFAULT_KEY_FEATURES", "FIELD_LABELS_ZH", "REPORT_FIELDS", "RISK_LEVEL_ZH",
    "AnomalyScorer", "DiagnosisReport", "DiagnosisService", "DiagnosisSettings", "ModelLoader",
    "ResultsModelLoader", "RiskRules", "SnapshotEvidence", "SnapshotModel", "diagnosis_dir", "risk_level",
]
