"""S1 轴承部分：包络谱。"""

import numpy as np
import pytest

from idam.bearing.metadata import CONDITIONS, FS, SNAPSHOT_SAMPLES, fault_frequencies
from idam.bearing.spectrum import envelope_spectrum, envelope_window_peaks


def test_envelope_spectrum_recovers_modulation_frequency():
    bpfo = fault_frequencies(CONDITIONS["35Hz12kN"].shaft_freq)["BPFO"]
    t = np.arange(SNAPSHOT_SAMPLES) / FS
    # 3 kHz 共振载波被外圈故障频率调幅，包络为 1 + 0.5·cos(2π·BPFO·t)
    signal = (1 + 0.5 * np.cos(2 * np.pi * bpfo * t)) * np.cos(2 * np.pi * 3000 * t)

    freqs, amplitude = envelope_spectrum(signal, FS)

    assert freqs[1] == pytest.approx(FS / SNAPSHOT_SAMPLES)
    band = freqs > 5  # 跳过直流附近
    peak = freqs[band][np.argmax(amplitude[band])]
    assert peak == pytest.approx(bpfo, abs=FS / SNAPSHOT_SAMPLES)
    # 谱峰远高于其他频点（频点不对齐时有泄漏，峰值略低于 0.5）
    assert 0.3 < amplitude[band].max() <= 0.5 + 1e-9
    assert np.median(amplitude[band]) < 0.01


def test_envelope_window_peaks_finds_the_peak_and_flags_truncated_windows():
    bpfo = fault_frequencies(CONDITIONS["35Hz12kN"].shaft_freq)["BPFO"]
    t = np.arange(SNAPSHOT_SAMPLES) / FS
    signal = (1 + 0.5 * np.cos(2 * np.pi * bpfo * t)) * np.cos(2 * np.pi * 3000 * t)
    freqs, amplitude = envelope_spectrum(signal, FS)
    level = np.median(amplitude[(freqs > 5) & (freqs <= 600)])

    between_bins = 100.5 * FS / SNAPSHOT_SAMPLES  # 两个频点正中间
    centered, beside, empty = envelope_window_peaks(signal, FS, [(bpfo, 2.0), (bpfo + 3.0, 2.0), (between_bins, 0.1)])

    assert centered.freq_hz == pytest.approx(bpfo, abs=FS / SNAPSHOT_SAMPLES) and centered.is_local_max
    assert centered.ratio == pytest.approx(amplitude[freqs > 5].max() / level)
    # 窗口只盖住峰的一侧：最大值在窗口边缘上，不是局部极大值
    assert bpfo + 1.0 <= beside.freq_hz <= bpfo + 1.0 + FS / SNAPSHOT_SAMPLES and not beside.is_local_max
    # 窗口内没有频点：半宽小于频率分辨率的一半，且中心在两个频点正中间
    assert (empty.freq_hz, empty.ratio, empty.is_local_max) == (None, None, False)
