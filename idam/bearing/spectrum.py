"""单边频谱与希尔伯特包络谱。"""

import numpy as np
from scipy.signal import hilbert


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
