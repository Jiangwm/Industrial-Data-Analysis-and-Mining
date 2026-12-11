"""单通道快照信号的时域、频域特征。

频域特征基于去均值后的单边幅值谱与功率谱（定义见 idam.bearing.spectrum.one_sided_spectrum），
频带能量之和等于信号方差。
"""

import numpy as np

from idam.bearing.spectrum import one_sided_spectrum

# 频带能量的频带划分，左闭右开，单位 Hz
BANDS = {"0_1k": (0.0, 1_000.0), "1_3k": (1_000.0, 3_000.0), "3_6k": (3_000.0, 6_000.0)}

_TINY = np.finfo(np.float64).tiny  # 防止 log(0)


def _safe_ratio(numerator: float, denominator: float) -> float:
    """比值类特征在退化信号（如全零、常数）上没有定义，记为 0。"""
    return float(numerator / denominator) if denominator != 0 else 0.0


def _moments(values: np.ndarray) -> tuple[float, float, float, float]:
    """均值、方差、偏度、峭度（峭度不减 3，正态分布为 3）。"""
    mean = float(np.mean(values))
    centered = values - mean
    variance = float(np.mean(centered**2))
    std = np.sqrt(variance)
    skewness = _safe_ratio(np.mean(centered**3), std**3)
    kurtosis = _safe_ratio(np.mean(centered**4), variance**2)
    return mean, variance, skewness, kurtosis


def time_features(x: np.ndarray) -> dict[str, float]:
    mean, variance, skewness, kurtosis = _moments(x)
    abs_x = np.abs(x)
    rms = float(np.sqrt(np.mean(x**2)))
    peak = float(np.max(abs_x))
    mean_abs = float(np.mean(abs_x))
    mean_sqrt_abs = float(np.mean(np.sqrt(abs_x)))
    return {
        "mean": mean,
        "rms": rms,
        "peak": peak,
        "peak_to_peak": float(np.max(x) - np.min(x)),
        "variance": variance,
        "std": float(np.sqrt(variance)),
        "skewness": skewness,
        "kurtosis": kurtosis,
        "crest_factor": _safe_ratio(peak, rms),  # 峰值因子
        "shape_factor": _safe_ratio(rms, mean_abs),  # 波形因子
        "impulse_factor": _safe_ratio(peak, mean_abs),  # 脉冲因子
        "margin_factor": _safe_ratio(peak, mean_sqrt_abs**2),  # 裕度因子
    }


def frequency_features(x: np.ndarray, fs: float) -> dict[str, float]:
    freqs, amplitude, power = one_sided_spectrum(x, fs)
    total = float(np.sum(power))
    # 谱形状统计不含直流频点：去均值后直流功率约为 0，留着会压低几何均值、拉偏谱平坦度
    shape_amplitude, shape_power = amplitude[1:], power[1:]
    spec_mean, spec_var, spec_skewness, spec_kurtosis = _moments(shape_amplitude)

    shape_total = float(np.sum(shape_power))
    p = shape_power / shape_total if shape_total > 0 else np.zeros_like(shape_power)
    nonzero = p[p > 0]
    entropy = _safe_ratio(-np.sum(nonzero * np.log(nonzero)), np.log(len(p)))  # 归一化到 0~1
    flatness = _safe_ratio(np.exp(np.mean(np.log(shape_power + _TINY))), np.mean(shape_power))  # 几何均值 / 算术均值

    features = {
        "spec_mean": spec_mean,
        "spec_var": spec_var,
        "spec_skewness": spec_skewness,
        "spec_kurtosis": spec_kurtosis,
        "spec_entropy": entropy,
        "spec_flatness": flatness,
    }
    for name, (lo, hi) in BANDS.items():
        energy = float(np.sum(power[(freqs >= lo) & (freqs < hi)]))
        features[f"band_{name}_energy"] = energy
        features[f"band_{name}_ratio"] = _safe_ratio(energy, total)
    return features


def channel_features(signal: np.ndarray, fs: float) -> dict[str, float]:
    """单通道信号的全部时域与频域特征。"""
    x = np.asarray(signal, dtype=np.float64)
    return time_features(x) | frequency_features(x, fs)
