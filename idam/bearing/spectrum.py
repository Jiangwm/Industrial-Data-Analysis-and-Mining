"""单边频谱、希尔伯特包络谱，以及包络谱在指定频率窗口内的峰值。"""

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
from scipy.signal import hilbert

REFERENCE_MIN_FREQ = 5.0  # 包络谱参考水平从 5 Hz 起算，跳过直流附近


def one_sided_spectrum(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """去均值后的单边谱，返回 (频率, 幅值谱, 功率谱)。

    - 幅值谱：单频余弦 A·cos(2πft) 在对应频点上的值为 A。
    - 功率谱：满足 Parseval 关系，各频点之和等于信号方差；单频余弦的功率为 A²/2。
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    spectrum = np.abs(np.fft.rfft(x - np.mean(x))) / n
    # 除直流和（偶数点时的）奈奎斯特频点外，负频率的能量折叠到正频率上
    fold = np.full(len(spectrum), 2.0)
    fold[0] = 1.0
    if n % 2 == 0:
        fold[-1] = 1.0
    return np.fft.rfftfreq(n, d=1.0 / fs), spectrum * fold, spectrum**2 * fold


def envelope_spectrum(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """希尔伯特包络谱，返回 (频率, 幅值谱)，用于对照 FTF/BPFO/BPFI/BSF 定位失效部位。

    包络先去均值，因此直流处接近 0；包络 1 + m·cos(2πf₀t) 在 f₀ 处的幅值为 m。
    """
    x = np.asarray(x, dtype=np.float64)
    envelope = np.abs(hilbert(x - np.mean(x)))
    freqs, amplitude, _ = one_sided_spectrum(envelope, fs)
    return freqs, amplitude


@dataclass(frozen=True)
class WindowPeak:
    """包络谱在一个频率窗口内的最大值。"""

    center_hz: float
    half_width_hz: float
    freq_hz: float | None    # 窗口内幅值最大的频点；窗口内没有频点或参考水平不为正时为 None
    ratio: float | None      # 该幅值 / 参考水平
    is_local_max: bool       # 该频点的幅值不低于左右相邻频点（不在窗口边缘上被截断）


def envelope_window_peaks(
    x: np.ndarray, fs: float, windows: Sequence[tuple[float, float]], max_freq: float = 600.0,
) -> list[WindowPeak]:
    """一个通道的包络谱在各窗口 [中心 − 半宽, 中心 + 半宽] 内的峰值，与 windows 同序。

    参考水平为 REFERENCE_MIN_FREQ < f ≤ max_freq 内包络谱幅值的中位数。轴承探索分析（idam.bearing.eda.envelope_peaks）
    与诊断依据（idam.bearing.diagnosis.evidence.fault_frequency_peaks）共用这一实现，只是窗口的取法不同。
    """
    f, a = envelope_spectrum(x, fs)
    band = (f > REFERENCE_MIN_FREQ) & (f <= max_freq)
    level = float(np.median(a[band])) if band.any() else math.nan
    peaks = []
    for center, half_width in windows:
        window = np.flatnonzero(np.abs(f - center) <= half_width)
        if len(window) == 0 or not level > 0:
            peaks.append(WindowPeak(float(center), float(half_width), None, None, False))
            continue
        i = int(window[np.argmax(a[window])])
        local = 0 < i < len(a) - 1 and a[i] >= a[i - 1] and a[i] >= a[i + 1]
        peaks.append(WindowPeak(float(center), float(half_width), float(f[i]), float(a[i] / level), bool(local)))
    return peaks
