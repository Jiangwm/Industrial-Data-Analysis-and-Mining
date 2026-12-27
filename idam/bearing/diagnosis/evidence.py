"""诊断依据：关键特征相对健康基线的变化，以及包络谱中命中的故障特征频率。"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from idam.bearing.metadata import CHANNELS, FS
from idam.bearing.preprocessing import is_signed_feature, normalize_by_baseline
from idam.bearing.spectrum import REFERENCE_MIN_FREQ, envelope_window_peaks


def _finite_or_none(value) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


@dataclass(frozen=True)
class EnvelopeSettings:
    """包络谱峰值搜索与命中判定，取自 configs/bearing.toml 的 [diagnosis.envelope]。"""

    tolerance_hz: float = 2.0     # 基频搜索窗口半宽的下限（Hz）
    rel_tolerance: float = 0.02   # 基频搜索窗口半宽相对理论频率的比例；半宽取两者中较大的一个
    harmonics: int = 2            # 证据中列出 1~harmonics 倍频
    max_freq: float = 600.0       # 参考水平 = 5 Hz~max_freq 内包络谱幅值的中位数
    min_peak_ratio: float = 10.0  # 1 倍频处的峰值不低于参考水平的这个倍数、且为局部极大值时算命中

    def __post_init__(self):
        if (self.tolerance_hz <= 0 or self.rel_tolerance < 0 or self.harmonics < 1
                or self.max_freq <= REFERENCE_MIN_FREQ or self.min_peak_ratio <= 0):
            raise ValueError(f"包络谱设置不合法：{self}")

    def half_width(self, base_hz: float, order: int = 1) -> float:
        """理论频率 base_hz 的第 order 倍频的搜索窗口半宽：order × max(tolerance_hz, rel_tolerance × base_hz)。

        实测故障频率比理论值高约 0.6%~1.4%（转速波动与打滑），偏差与频率成正比，并随倍频放大。
        """
        return order * max(self.tolerance_hz, self.rel_tolerance * base_hz)


@dataclass(frozen=True)
class FaultFrequencyPeak:
    """一个故障特征频率的某个倍频附近的包络谱峰值，取两个通道中更突出的一个。"""

    name: str                   # FTF / BPFO / BPFI / BSF
    order: int                  # 倍频，1 为基频
    theoretical_hz: float       # order × 理论频率
    half_width_hz: float        # 搜索窗口为 theoretical_hz ± half_width_hz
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
    # 同时命中了更低的故障特征频率（实际上只有 FTF），且它的第 harmonic_order 倍频落在本频率的搜索窗口内时，
    # 这个峰可能只是那个频率的倍频，如 BPFO = 滚动体数 × FTF。否则为 None
    possibly_harmonic_of: str | None = None
    harmonic_order: int | None = None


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

    包络谱、参考水平与窗口内的峰值搜索用 idam.bearing.spectrum.envelope_window_peaks（与 3.3 节 eda.envelope_peaks
    相同）；窗口半宽为 EnvelopeSettings.half_width，随频率与倍频放大。

    Args:
        signal: 形状 (点数, 2) 的原始信号，列依次为水平、竖直通道（见 idam.bearing.dataset.load_snapshot）。
        fault_freqs: {名称: 理论频率 Hz}，如 idam.bearing.metadata.bearing_fault_frequencies 的结果。

    Returns:
        按 fault_freqs 的顺序、每个频率按倍频从低到高排列。每项取两个通道中更突出的峰：
        先看是否为局部极大值，再看峰值倍数。
    """
    signal = np.asarray(signal, dtype=np.float64)
    targets = [
        (name, order, order * base, settings.half_width(base, order))
        for name, base in fault_freqs.items()
        for order in range(1, settings.harmonics + 1)
    ]
    windows = [(center, half_width) for _, _, center, half_width in targets]
    by_channel = [
        (channel, envelope_window_peaks(signal[:, col], fs, windows, settings.max_freq))
        for col, channel in enumerate(CHANNELS)
    ]

    peaks = []
    for k, (name, order, center, half_width) in enumerate(targets):
        candidates = [(channel, found[k]) for channel, found in by_channel if found[k].ratio is not None]
        if not candidates:
            peaks.append(FaultFrequencyPeak(name, order, center, half_width, None, None, None, False))
            continue
        channel, best = max(candidates, key=lambda c: (c[1].is_local_max, c[1].ratio))
        peaks.append(FaultFrequencyPeak(name, order, center, half_width, best.freq_hz, best.ratio, channel, best.is_local_max))
    return peaks


def is_match(peak: FaultFrequencyPeak, min_peak_ratio: float) -> bool:
    """命中判定：只看基频，峰值为局部极大值且不低于参考水平的 min_peak_ratio 倍。

    不用倍频判定：工况 1 下 3×BSF（216.99 Hz）与 2×BPFO（215.81 Hz）只差 1.2 Hz，落在同一搜索窗口内。
    """
    return peak.order == 1 and peak.is_local_max and peak.peak_ratio is not None and peak.peak_ratio >= min_peak_ratio


def _harmonic_source(peak: FaultFrequencyPeak, lower: Sequence[FaultFrequencyPeak]) -> tuple[str, int] | None:
    """lower 中第一个“某个整数倍（≥ 2）落在 peak 的搜索窗口内”的频率，返回 (名称, 倍数)。"""
    for source in lower:
        order = round(peak.theoretical_hz / source.theoretical_hz)
        if order >= 2 and abs(order * source.theoretical_hz - peak.theoretical_hz) <= peak.half_width_hz:
            return source.name, order
    return None


def match_fault_frequencies(peaks: Sequence[FaultFrequencyPeak], min_peak_ratio: float) -> dict[str, FaultFrequencyMatch]:
    """命中的故障特征频率 {名称: FaultFrequencyMatch}，按峰值倍数从大到小排列。

    冲击序列的包络谱在其频率的各整数倍处都有峰。若同时命中了理论频率更低的故障特征频率 S，且 S 的某个整数倍
    落在本频率的搜索窗口内，就标记 possibly_harmonic_of = S：仅凭包络谱分不清两者。本试验轴承 BPFO = 8 × FTF，
    BPFI 的窗口内也有 13 × FTF，所以命中 FTF 时 BPFO、BPFI 都会被标记。
    """
    second = {p.name: p.peak_ratio for p in peaks if p.order == 2}
    matched = [p for p in peaks if is_match(p, min_peak_ratio)]
    lower_first = sorted(matched, key=lambda p: p.theoretical_hz)
    out = {}
    for p in sorted(matched, key=lambda p: -p.peak_ratio):
        source = _harmonic_source(p, [s for s in lower_first if s.theoretical_hz < p.theoretical_hz])
        out[p.name] = FaultFrequencyMatch(
            p.theoretical_hz, p.measured_hz, p.peak_ratio, p.channel, second.get(p.name),
            possibly_harmonic_of=None if source is None else source[0],
            harmonic_order=None if source is None else source[1],
        )
    return out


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
            kind="difference" if is_signed_feature(c) else "ratio",
        )
        for c in features
    ]
