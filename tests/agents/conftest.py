"""诊断智能体测试用的假诊断服务与清空的大模型配置环境。不读取数据集、不加载模型、不调用大模型。"""

import numpy as np
import pandas as pd
import pytest

from idam.bearing.diagnosis import (
    DiagnosisReport,
    DiagnosisSettings,
    FaultFrequencyMatch,
    FaultFrequencyPeak,
    FeatureChange,
    SnapshotEvidence,
)
from idam.bearing.metadata import get_bearing
from idam.llm import ENV_API_KEY, ENV_BASE_URL, ENV_DOTENV, ENV_FALLBACK_API_KEY, ENV_MODEL, ENV_TEMPERATURE, ENV_TIMEOUT

KEY_FEATURES = ("h_rms", "v_rms", "h_kurtosis")
THRESHOLD = 0.6018


class FakeDiagnosisService:
    """第 onset 个快照起每个快照都异常，第 onset + 2 个起触发预测（连续 3 个）；isolated 中的快照单独异常。

    数值都带 4 位以上小数，便于检查工具与报告是否原样取用。calls 记录每次调用。
    """

    def __init__(self, onset: int = 30, isolated: tuple[int, ...] = (12,)):
        self.onset = onset
        self.isolated = set(isolated)
        self.settings = DiagnosisSettings()
        self.calls: list[tuple[str, str, int]] = []

    def _check(self, bearing_id: str, k: int) -> None:
        lifetime = get_bearing(bearing_id).lifetime_min
        if not 1 <= k <= lifetime:
            raise ValueError(f"{bearing_id} 的快照序号应在 1 ~ {lifetime} 之间，实际为 {k}")

    def _anomalous(self, i: int) -> bool:
        return i >= self.onset or i in self.isolated

    def score(self, i: int) -> float:
        return 0.71234 if self._anomalous(i) else 0.41234 + i * 1e-4

    def change(self, feature: str, k: int) -> float:
        return 1.0 + KEY_FEATURES.index(feature) * 0.1 + (0.0123 * k if k >= self.onset else 0.0)

    def diagnose(self, bearing_id: str, k: int) -> DiagnosisReport:
        self._check(bearing_id, k)
        self.calls.append(("diagnose", bearing_id, k))
        lifetime = get_bearing(bearing_id).lifetime_min
        consecutive = 0
        for i in range(k, 0, -1):
            if not self._anomalous(i):
                break
            consecutive += 1
        triggered = k >= self.onset + 2
        matched = {"BPFO": FaultFrequencyMatch(107.91, 108.5938, 47.9072, "h", 3.2109)} if triggered else {}
        return DiagnosisReport(
            bearing_id=bearing_id, condition=get_bearing(bearing_id).condition, snapshot_index=k,
            life_progress=k / lifetime, is_anomalous=self._anomalous(k), anomaly_score=self.score(k),
            anomaly_threshold=THRESHOLD, consecutive_anomalies=consecutive, triggered=triggered,
            anomaly_start_index=self.onset if triggered else None,
            anomaly_duration_min=k - self.onset + 1 if triggered else None,
            failure_location="outer_race" if triggered else None,
            failure_location_confidence=0.97168 if triggered else None,
            failure_location_probabilities=(
                {"outer_race": 0.97168, "inner_race": 0.01234, "cage": 0.00987, "compound": 0.00611} if triggered else None
            ),
            rul_norm_pred=0.34871 if triggered else None,
            rul_pred_min=53.68528 if triggered else None,
            rul_lower_min=18.54982 if triggered else None,
            rul_upper_min=125.83099 if triggered else None,
            key_feature_changes={f: self.change(f, k) for f in KEY_FEATURES},
            matched_fault_frequencies=matched,
            risk_level=("high" if k - self.onset + 1 >= 30 else "medium") if triggered else "low",
        )

    def anomaly_curve(self, bearing_id: str, k: int) -> pd.DataFrame:
        self._check(bearing_id, k)
        self.calls.append(("anomaly_curve", bearing_id, k))
        index = np.arange(1, k + 1)
        flags = np.array([self._anomalous(i) for i in index])
        consecutive = np.zeros(k, dtype=int)
        for j, flag in enumerate(flags):
            consecutive[j] = consecutive[j - 1] + 1 if flag and j else int(flag)
        return pd.DataFrame({
            "snapshot_index": index,
            "life_progress": index / get_bearing(bearing_id).lifetime_min,
            "anomaly_score": [self.score(i) for i in index],
            "anomaly_threshold": THRESHOLD,
            "is_anomalous": flags,
            "consecutive_anomalies": consecutive,
            "triggered": index >= self.onset + 2,
        })

    def evidence(self, bearing_id: str, k: int) -> SnapshotEvidence:
        self._check(bearing_id, k)
        self.calls.append(("evidence", bearing_id, k))
        report = self.diagnose(bearing_id, k)
        self.calls.pop()
        changes = [
            FeatureChange(f, value=0.5 * self.change(f, k), baseline=0.5, change=self.change(f, k), kind="ratio")
            for f in KEY_FEATURES
        ]
        ratio = 47.9072 if report.triggered else 3.4567
        peaks = [
            FaultFrequencyPeak("BPFO", 1, 107.91, 2.1582, 108.5938, ratio, "h", True),
            FaultFrequencyPeak("BPFO", 2, 215.82, 4.3164, 217.1875, 3.2109, "h", True),
        ]
        return SnapshotEvidence(
            bearing_id, k, report.life_progress, changes, peaks, dict(report.matched_fault_frequencies),
            min_peak_ratio=10.0, tolerance_hz=2.0, rel_tolerance=0.02,
        )


@pytest.fixture
def fake_service() -> FakeDiagnosisService:
    return FakeDiagnosisService()


LLM_ENV_NAMES = (ENV_BASE_URL, ENV_MODEL, ENV_API_KEY, ENV_FALLBACK_API_KEY, ENV_TEMPERATURE, ENV_TIMEOUT)


@pytest.fixture
def clean_llm_env(monkeypatch, tmp_path):
    """删除大模型配置的环境变量，并用 IDAM_LLM_DOTENV 让默认的 .env 指向临时目录中不存在的文件
    （页面中的 load_llm_settings() 也不会读到项目的 .env）。返回该 .env 路径。"""
    for name in LLM_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    dotenv = tmp_path / ".env"
    monkeypatch.setenv(ENV_DOTENV, str(dotenv))
    return dotenv
