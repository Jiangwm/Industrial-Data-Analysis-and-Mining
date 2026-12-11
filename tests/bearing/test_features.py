"""S1 轴承部分：快照特征表中的时域、频域特征。

期望值来自解析解：幅值为 A 的余弦信号 RMS = A/√2、峭度 = 1.5、平均绝对值 = 2A/π 等。
"""

import math

import numpy as np
import pytest

from idam.bearing.dataset import build_snapshot_table
from idam.bearing.metadata import FS

N = 256  # 频率分辨率 FS / N = 100 Hz，下面的单频信号都落在整数频点上
t = np.arange(N) / FS

TIME_FEATURES = [
    "mean", "rms", "peak", "peak_to_peak", "variance", "std", "skewness", "kurtosis",
    "crest_factor", "shape_factor", "impulse_factor", "margin_factor",
]
FREQ_FEATURES = [
    "spec_mean", "spec_var", "spec_skewness", "spec_kurtosis", "spec_entropy", "spec_flatness",
    "band_0_1k_energy", "band_0_1k_ratio", "band_1_3k_energy", "band_1_3k_ratio",
    "band_3_6k_energy", "band_3_6k_ratio",
]


def cosine(freq: float, amplitude: float = 2.0) -> np.ndarray:
    return amplitude * np.cos(2 * np.pi * freq * t)


def first_row(data_root, write_bearing, horizontal, vertical):
    write_bearing("Bearing1_5", signal=lambda i: (horizontal, vertical))
    table = build_snapshot_table(data_root, ["Bearing1_5"], progress=(0.0, 1.0))
    return table.iloc[0]


def test_both_channels_have_all_time_and_frequency_features(data_root, write_bearing):
    rng = np.random.default_rng(0)
    row = first_row(data_root, write_bearing, rng.normal(size=N), rng.normal(size=N))

    for channel in ("h", "v"):
        for name in TIME_FEATURES + FREQ_FEATURES:
            assert np.isfinite(row[f"{channel}_{name}"]), f"{channel}_{name}"


def test_time_features_of_a_cosine(data_root, write_bearing):
    # 400 Hz 余弦每周期 64 点，采样点恰好包含 +2 和 -2
    row = first_row(data_root, write_bearing, cosine(400), cosine(400) + 1.0)

    assert row["h_mean"] == pytest.approx(0.0, abs=1e-12)
    assert row["v_mean"] == pytest.approx(1.0)
    assert row["h_rms"] == pytest.approx(math.sqrt(2))
    assert row["h_peak"] == pytest.approx(2.0)
    assert row["h_peak_to_peak"] == pytest.approx(4.0)
    assert row["h_variance"] == pytest.approx(2.0)
    assert row["h_std"] == pytest.approx(math.sqrt(2))
    assert row["h_skewness"] == pytest.approx(0.0, abs=1e-9)
    assert row["h_kurtosis"] == pytest.approx(1.5)
    assert row["h_crest_factor"] == pytest.approx(math.sqrt(2))
    # 以下三项依赖平均绝对值等，离散采样与连续解析解有微小差异
    assert row["h_shape_factor"] == pytest.approx(math.pi / (2 * math.sqrt(2)), rel=1e-3)
    assert row["h_impulse_factor"] == pytest.approx(math.pi / 2, rel=1e-3)
    # √|cos| 在过零点处有尖点，每周期 64 点时离散误差约 1%（点数增大时收敛到 1.71879）
    assert row["h_margin_factor"] == pytest.approx(1.71879, rel=2e-2)


def test_band_energy_follows_tone_frequency(data_root, write_bearing):
    row = first_row(data_root, write_bearing, cosine(400) + cosine(2000), cosine(4000))

    # 水平通道：400 Hz 与 2 kHz 各占一半能量，每个余弦的能量（方差）为 A²/2 = 2
    assert row["h_band_0_1k_energy"] == pytest.approx(2.0)
    assert row["h_band_1_3k_energy"] == pytest.approx(2.0)
    assert row["h_band_3_6k_energy"] == pytest.approx(0.0, abs=1e-12)
    assert row["h_band_0_1k_ratio"] == pytest.approx(0.5)
    assert row["h_band_1_3k_ratio"] == pytest.approx(0.5)
    # 竖直通道：4 kHz 全部落在 3–6 kHz
    assert row["v_band_3_6k_ratio"] == pytest.approx(1.0)
    assert row["v_band_0_1k_ratio"] == pytest.approx(0.0, abs=1e-12)


def test_spectral_shape_separates_tone_from_white_noise(data_root, write_bearing):
    noise = np.random.default_rng(0).normal(size=N)
    row = first_row(data_root, write_bearing, cosine(400), noise)

    # 单频信号：能量集中在 1 个频点，谱熵与谱平坦度接近 0
    # 谱形状统计不含直流：单边谱 129 个频点去掉直流后剩 128 个，其中只有 1 个为 A
    assert row["h_spec_entropy"] == pytest.approx(0.0, abs=1e-6)
    assert row["h_spec_flatness"] < 1e-6
    assert row["h_spec_mean"] == pytest.approx(2.0 / 128)
    # 白噪声：能量均匀分布，谱熵接近 1，谱平坦度约为 e^-γ ≈ 0.56
    assert row["v_spec_entropy"] > 0.85
    assert 0.45 < row["v_spec_flatness"] < 0.7
