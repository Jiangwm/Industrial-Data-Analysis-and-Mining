"""诊断依据：关键特征相对健康基线的变化，以及包络谱中命中的故障特征频率。"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from idam.bearing.metadata import CHANNELS, FS
from idam.bearing.preprocessing import SIGNED_FEATURES, normalize_by_baseline
from idam.bearing.spectrum import envelope_spectrum

NOISE_MIN_FREQ = 5.0  # 包络谱参考水平从 5 Hz 起算，跳过直流附近（同 idam.bearing.eda.envelope_peaks）


def _finite_or_none(value) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


@dataclass(frozen=True)
class EnvelopeSettings:
    """包络谱峰值搜索与命中判定，取自 configs/bearing.toml 的 [diagnosis.envelope]。"""

    tolerance_hz: float = 2.0    # 第 k 倍频的搜索窗口为 k·理论频率 ±k·tolerance_hz（转速波动与打滑造成的偏差随倍频放大）
    harmonics: int = 2           # 证据中列出 1~harmonics 倍频
    max_freq: float = 600.0      # 参考水平 = 5 Hz~max_freq 内包络谱幅值的中位数
    min_peak_ratio: float = 10.0  # 1 倍频处的峰值不低于参考水平的这个倍数、且为局部极大值时算命中

    def __post_init__(self):
        if self.tolerance_hz <= 0 or self.harmonics < 1 or self.max_freq <= NOISE_MIN_FREQ or self.min_peak_ratio <= 0:
            raise ValueError(f"包络谱设置不合法：{self}")


@dataclass(frozen=True)
class FaultFrequencyPeak:
    """一个故障特征频率的某个倍频附近的包络谱峰值，取两个通道中更突出的一个。"""

    name: str                   # FTF / BPFO / BPFI / BSF
    order: int                  # 倍频，1 为基频
    theoretical_hz: float       # order × 理论频率
    measured_hz: float | None   # 搜索窗口内包络谱最大值所在的频率；窗口内没有频点时为 None
    peak_ratio: float | None    # 该峰值 / 参考水平
    channel: str | None         # "h"（水平）或 "v"（竖直）
    is_local_max: bool          # 峰值不在窗口边缘上（否则真正的峰在窗口外，可能是相邻的转频谐波）


@dataclass(frozen=True)
class FaultFrequencyMatch:
    """诊断报告中一个命中的故障特征频率。"""

    theoretical_hz: float
    measured_hz: float
    peak_ratio: float
    channel: str
    second_harmonic_ratio: float | None  # 2 倍频处的峰值倍数，只作参考，不参与命中判定


@dataclass(frozen=True)
class FeatureChange:
    feature: str          # 特征列名，如 h_rms
    value: float          # 当前快照的特征值
    baseline: float       # 健康基线
    change: float | None  # kind 为 "ratio" 时为 value / baseline，"difference" 时为 value − baseline；基线为 0 时为 None
    kind: str


def fault_frequency_peaks(
    signal: np.ndarray, fault_freqs: Mapping[str, float], fs: float = FS, settings: EnvelopeSettings = EnvelopeSettings(),
) -> list[FaultFrequencyPeak]:
    """快照两个通道的希尔伯特包络谱在各故障特征频率 1~harmonics 倍频附近的峰值。

    Args:
        signal: 形状 (点数, 通道数) 的原始信号，列依次为水平、竖直通道（见 idam.bearing.dataset.load_snapshot）。
        fault_freqs: {名称: 理论频率 Hz}，如 idam.bearing.metadata.bearing_fault_frequencies 的结果。

    Returns:
        按 fault_freqs 的顺序、每个频率按倍频从低到高排列。每项取两个通道中更突出的峰：
        先看是否为局部极大值，再看峰值倍数。
    """
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim == 1:
        signal = signal[:, None]
    spectra = []
    for col, channel in enumerate(CHANNELS[: signal.shape[1]]):
        f, a = envelope_spectrum(signal[:, col], fs)
        band = (f > NOISE_MIN_FREQ) & (f <= settings.max_freq)
        level = float(np.median(a[band])) if band.any() else math.nan
        spectra.append((channel, f, a, level))

    peaks = []
    for name, base in fault_freqs.items():
        for order in range(1, settings.harmonics + 1):
            target = order * base
            best = None  # (is_local_max, ratio, channel, measured_hz)
            for channel, f, a, level in spectra:
                window = np.flatnonzero(np.abs(f - target) <= order * settings.tolerance_hz)
                if len(window) == 0 or not level > 0:
                    continue
                i = int(window[np.argmax(a[window])])
                local = 0 < i < len(a) - 1 and a[i] >= a[i - 1] and a[i] >= a[i + 1]
                candidate = (bool(local), float(a[i] / level), channel, float(f[i]))
                if best is None or candidate[:2] > best[:2]:
                    best = candidate
            if best is None:
                peaks.append(FaultFrequencyPeak(name, order, float(target), None, None, None, False))
            else:
                local, ratio, channel, measured = best
                peaks.append(FaultFrequencyPeak(name, order, float(target), measured, ratio, channel, local))
    return peaks


def is_match(peak: FaultFrequencyPeak, min_peak_ratio: float) -> bool:
    """命中判定：只看基频，峰值为局部极大值且不低于参考水平的 min_peak_ratio 倍。

    不用倍频判定：工况 1 下 3×BSF（216.99 Hz）与 2×BPFO（215.81 Hz）只差 1.2 Hz，落在同一搜索窗口内。
    """
    return peak.order == 1 and peak.is_local_max and peak.peak_ratio is not None and peak.peak_ratio >= min_peak_ratio


def match_fault_frequencies(peaks: Sequence[FaultFrequencyPeak], min_peak_ratio: float) -> dict[str, FaultFrequencyMatch]:
    """命中的故障特征频率 {名称: FaultFrequencyMatch}，按峰值倍数从大到小排列。"""
    second = {p.name: p.peak_ratio for p in peaks if p.order == 2}
    matched = sorted((p for p in peaks if is_match(p, min_peak_ratio)), key=lambda p: -p.peak_ratio)
    return {
        p.name: FaultFrequencyMatch(p.theoretical_hz, p.measured_hz, p.peak_ratio, p.channel, second.get(p.name))
        for p in matched
    }


def feature_changes(
    snapshot: Mapping[str, float], bearing_id: str, baselines: pd.DataFrame, features: Sequence[str],
) -> list[FeatureChange]:
    """快照的若干特征相对所属轴承健康基线的变化，规则同 normalize_by_baseline（均值、偏度类为差值，其余为倍数）。"""
    missing = [c for c in features if c not in snapshot]
    if missing:
        raise KeyError(f"快照缺少特征：{', '.join(missing)}")
    row = pd.DataFrame([{"bearing_id": bearing_id, **{c: snapshot[c] for c in features}}])
    changes = normalize_by_baseline(row, baselines).iloc[0]
    return [
        FeatureChange(
            feature=c,
            value=float(snapshot[c]),
            baseline=float(baselines.loc[bearing_id, c]),
            change=_finite_or_none(changes[c]),
            kind="difference" if c.split("_", 1)[1] in SIGNED_FEATURES else "ratio",
        )
        for c in features
    ]
