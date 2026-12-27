"""诊断服务结果 → 交给大模型的 JSON：诊断智能体的工具输出与诊断报告的生成共用。

浮点数保留 TOOL_FLOAT_DECIMALS 位小数（只为缩短输出；诊断报告的数据字段不经过这里，直接取自 DiagnosisReport）。
每个输出都带上中文名（失效部位、风险等级、状态、特征），以及判断规则的数值（连续多少个异常快照触发等），
让回答中出现的规则数字也有来源。真实失效部位、真实剩余寿命与总寿命不进入任何输出；寿命进度 life_progress
（= 快照序号 / 总寿命，回放时才知道）也不交给大模型（HIDDEN_FIELDS），否则可以由它反推总寿命和真实剩余寿命。
"""

from collections.abc import Mapping
import json
import math

import pandas as pd

from idam.bearing.diagnosis import RISK_LEVEL_ZH, DiagnosisReport, DiagnosisSettings, SnapshotEvidence, trigger_transitions
from idam.bearing.metadata import FAILURE_LOCATION_ZH

TOOL_FLOAT_DECIMALS = 4
HIDDEN_FIELDS = ("life_progress",)  # 诊断报告中不交给大模型的字段

STATUS_NORMAL, STATUS_WATCH, STATUS_TRIGGERED = "normal", "watch", "triggered"
STATUS_ZH = {
    STATUS_NORMAL: "正常",
    STATUS_WATCH: "偶发异常（未触发预测）",
    STATUS_TRIGGERED: "持续异常（已触发预测）",
}
STATUS_SHORT_ZH = {STATUS_NORMAL: "正常", STATUS_WATCH: "偶发异常", STATUS_TRIGGERED: "已触发预测"}  # 界面指标用
CHANNEL_ZH = {"h": "水平", "v": "竖直"}
ANOMALY_START_NOTE = (
    "anomaly_start_index（异常起始快照序号）是触发预测的那一段连续异常快照的第一个快照，"
    "此前单独出现、没有连成触发所需个数的异常快照不算异常起始；anomaly_duration_min 从它算起"
)
_FEATURE_STAT_ZH = {
    "rms": "RMS", "peak": "峰值", "kurtosis": "峭度", "p2p": "峰峰值", "mean": "均值", "std": "标准差",
    "var": "方差", "skewness": "偏度", "crest_factor": "峰值因子", "shape_factor": "波形因子",
    "impulse_factor": "脉冲因子", "margin_factor": "裕度因子",
}


def status_of(report: DiagnosisReport) -> str:
    """normal：当前快照正常且未触发；watch：当前快照异常但连续异常快照数不足、未触发；triggered：已触发预测。"""
    if report.triggered:
        return STATUS_TRIGGERED
    return STATUS_WATCH if report.is_anomalous else STATUS_NORMAL


def feature_label_zh(feature: str) -> str:
    """h_rms → “水平 RMS”，h_kurtosis → “水平峭度”；不认识的特征名原样返回。"""
    channel, _, stat = feature.partition("_")
    if channel in CHANNEL_ZH and stat in _FEATURE_STAT_ZH:
        name = _FEATURE_STAT_ZH[stat]
        return f"{CHANNEL_ZH[channel]}{' ' if name.isascii() else ''}{name}"
    return feature


def round_floats(obj, decimals: int = TOOL_FLOAT_DECIMALS):
    """递归地把浮点数四舍五入到 decimals 位，NaN / inf 改为 None（输出可严格写成 JSON）。"""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        return round(obj, decimals) if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {k: round_floats(v, decimals) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_floats(v, decimals) for v in obj]
    if hasattr(obj, "item"):  # numpy 标量
        return round_floats(obj.item(), decimals)
    return obj


def to_json(payload) -> str:
    return json.dumps(round_floats(payload), ensure_ascii=False, allow_nan=False)


def rules_payload(settings: DiagnosisSettings) -> dict:
    """诊断服务的判断规则（configs/bearing.toml 的 [diagnosis]）。"""
    return {
        "n_consecutive": settings.n_consecutive,
        "reset_after_normal": settings.reset_after_normal,
        "high_rul_norm": settings.risk.high_rul_norm,
        "high_duration_min": settings.risk.high_duration_min,
        "min_peak_ratio": settings.envelope.min_peak_ratio,
        "description_zh": (
            f"连续 {settings.n_consecutive} 个异常快照触发失效部位与剩余寿命预测，触发后连续 "
            f"{settings.reset_after_normal} 个正常快照复位；未触发为低风险，已触发且归一化剩余寿命 ≤ "
            f"{settings.risk.high_rul_norm} 或异常持续时间 ≥ {settings.risk.high_duration_min} 分钟为高风险，"
            f"其余为中风险；包络谱基频峰值不低于参考水平的 {settings.envelope.min_peak_ratio} 倍算命中"
        ),
    }


def diagnosis_payload(report: DiagnosisReport, settings: DiagnosisSettings) -> dict:
    """诊断报告的数据字段（不含 HIDDEN_FIELDS）+ 中文名 + 规则。"""
    status = status_of(report)
    data = {k: v for k, v in report.to_dict().items() if k not in HIDDEN_FIELDS}
    payload = data | {
        "status": status,
        "status_zh": STATUS_ZH[status],
        "failure_location_zh": FAILURE_LOCATION_ZH.get(report.failure_location) if report.failure_location else None,
        "risk_level_zh": RISK_LEVEL_ZH[report.risk_level],
        "key_feature_labels_zh": {f: feature_label_zh(f) for f in report.key_feature_changes},
        "rules": rules_payload(settings),
    }
    if not report.triggered:
        payload["note"] = "未触发预测：不给出失效部位与剩余寿命"
    payload["field_notes_zh"] = ANOMALY_START_NOTE
    return payload


def trigger_events(curve: pd.DataFrame) -> tuple[list[int], list[int]]:
    """异常分数曲线中每次触发预测、每次复位的快照序号（逐位置的判断见 trigger_transitions）。"""
    triggers, resets = trigger_transitions(curve["triggered"])
    index = curve["snapshot_index"].to_numpy()
    return [int(i) for i in index[triggers]], [int(i) for i in index[resets]]


def curve_payload(curve: pd.DataFrame, settings: DiagnosisSettings, recent: int = 10) -> dict:
    """异常分数曲线（DiagnosisService.anomaly_curve）的摘要与最近 recent 个快照的逐点结果。"""
    flags = curve["is_anomalous"].astype(bool)
    index = curve["snapshot_index"]
    anomalous = index[flags]
    top = curve.loc[curve["anomaly_score"].idxmax()]
    rows = curve.tail(recent)
    triggers, resets = trigger_events(curve)
    return {
        "snapshot_index": int(index.iloc[-1]),
        "anomaly_threshold": float(curve["anomaly_threshold"].iloc[0]),
        "n_snapshots": int(len(curve)),
        "n_anomalous": int(flags.sum()),
        "first_anomalous_index": int(anomalous.iloc[0]) if len(anomalous) else None,
        "max_score": float(top["anomaly_score"]),
        "max_score_index": int(top["snapshot_index"]),
        "trigger_indices": triggers,   # 每次触发预测的快照
        "reset_indices": resets,       # 每次复位的快照
        "currently_triggered": bool(curve["triggered"].iloc[-1]),
        "recent": [
            {
                "snapshot_index": int(r.snapshot_index),
                "anomaly_score": float(r.anomaly_score),
                "is_anomalous": bool(r.is_anomalous),
                "consecutive_anomalies": int(r.consecutive_anomalies),
                "triggered": bool(r.triggered),
            }
            for r in rows.itertuples(index=False)
        ],
        "rules": rules_payload(settings),
        "note": (
            "first_anomalous_index 是第一个异常分数超过阈值的快照，可能只是单独出现的偶发异常；"
            "trigger_indices 是每次触发预测的快照。" + ANOMALY_START_NOTE
        ),
    }


def evidence_payload(evidence: SnapshotEvidence) -> dict:
    """一个快照的诊断依据：关键特征（值、健康基线、倍数）与 4 个故障特征频率 1、2 倍频处的包络谱峰值。"""
    payload = {k: v for k, v in evidence.to_dict().items() if k not in HIDDEN_FIELDS}
    for change in payload["feature_changes"]:
        change["label_zh"] = feature_label_zh(change["feature"])
    payload["channel_labels_zh"] = CHANNEL_ZH
    payload["note"] = (
        "feature_changes 的 change 为相对健康基线的倍数（kind 为 difference 时为差值）；"
        "fault_frequency_peaks 的 peak_ratio 为峰值 / 参考水平，基频为局部极大值且不低于 min_peak_ratio 倍时算命中；"
        "possibly_harmonic_of 不为空表示该峰可能只是更低频率（FTF）的倍频"
    )
    return payload
