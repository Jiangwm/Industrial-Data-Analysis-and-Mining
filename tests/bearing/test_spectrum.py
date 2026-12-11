"""S1 轴承部分：包络谱。"""

import numpy as np
import pytest

from idam.bearing.metadata import CONDITIONS, FS, SNAPSHOT_SAMPLES, fault_frequencies
from idam.bearing.spectrum import envelope_spectrum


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
