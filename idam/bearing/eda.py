"""轴承数据探索绘图：快照波形/频谱/包络谱、退化趋势、相关系数热力图与 PCA 解释方差。

函数返回 Figure，由 notebook 显示或保存。
"""

from collections.abc import Sequence
import math

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from idam.bearing.metadata import CONDITIONS, FAILURE_LOCATION_ZH, FS, bearing_fault_frequencies, get_bearing
from idam.bearing.splits import get_split_scheme
from idam.bearing.spectrum import envelope_spectrum, envelope_window_peaks, one_sided_spectrum
from idam.plotting import use_chinese_font

CHANNEL_ZH = ("水平", "竖直")
FAULT_COLORS = {"FTF": "tab:purple", "BPFO": "tab:red", "BPFI": "tab:green", "BSF": "tab:orange"}


def plot_snapshot(
    signal: np.ndarray,
    bearing_id: str,
    snapshot_index: int,
    max_envelope_freq: float = 600.0,
    harmonics: int = 3,
) -> Figure:
    """一个快照两个通道的波形、频谱与包络谱，包络谱上标出所属工况的 FTF/BPFO/BPFI/BSF 及其倍频。

    Args:
        signal: 形状 (点数, 2)，见 idam.bearing.dataset.load_snapshot。
        harmonics: 每个故障特征频率标出 1~harmonics 倍频，倍频用虚线。
    """
    use_chinese_font()
    bearing = get_bearing(bearing_id)
    shaft_freq = CONDITIONS[bearing.condition].shaft_freq
    freqs_fault = bearing_fault_frequencies(bearing_id)
    lifetime = bearing.lifetime_min
    t = np.arange(signal.shape[0]) / FS

    fig, axes = plt.subplots(3, 2, figsize=(13, 9))
    for col, name in enumerate(CHANNEL_ZH):
        x = signal[:, col]
        axes[0, col].plot(t, x, lw=0.4)
        axes[0, col].set(title=f"{name}通道波形", xlabel="时间 (s)", ylabel="加速度 (g)")

        f, amplitude, _ = one_sided_spectrum(x, FS)
        axes[1, col].plot(f / 1000, amplitude, lw=0.5)
        axes[1, col].set(title=f"{name}通道频谱", xlabel="频率 (kHz)", ylabel="幅值 (g)")

        f_env, a_env = envelope_spectrum(x, FS)
        band = f_env <= max_envelope_freq
        ax = axes[2, col]
        ax.plot(f_env[band], a_env[band], lw=0.7, color="black")
        top = a_env[band][f_env[band] > 5].max()
        for key, base in freqs_fault.items():
            for k in range(1, harmonics + 1):
                if k * base <= max_envelope_freq:
                    ax.axvline(k * base, color=FAULT_COLORS[key], lw=1 if k == 1 else 0.8,
                               ls="-" if k == 1 else ":", alpha=0.8, label=key if k == 1 else None)
        ax.axvline(shaft_freq, color="gray", lw=0.8, ls="--", label=f"转频 {shaft_freq:g} Hz")
        ax.set(title=f"{name}通道包络谱", xlabel="频率 (Hz)", ylabel="幅值 (g)", ylim=(0, top * 1.15))
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle(
        f"{bearing_id}（{FAILURE_LOCATION_ZH[bearing.failure_location]}，{bearing.condition}）"
        f"第 {snapshot_index} 个快照，寿命进度 {snapshot_index / lifetime:.0%}"
    )
    fig.tight_layout()
    return fig


def envelope_peaks(
    signal: np.ndarray, bearing_id: str, tolerance: float = 2.0, harmonics: int = 3, max_freq: float = 600.0
) -> pd.DataFrame:
    """包络谱在各故障特征频率及其倍频附近 ±tolerance Hz 内的峰值，以及该峰值相对 5 Hz ~ max_freq 包络谱中位数的倍数。

    每个倍频的窗口都是固定的 ±tolerance Hz（不随倍频或频率放大，与诊断依据的窗口不同），峰值搜索与参考水平
    用 idam.bearing.spectrum.envelope_window_peaks。行为 FTF/BPFO/BPFI/BSF 与倍频，列为水平、竖直通道的峰值频率与倍数。
    """
    targets = [
        (f"{k}×{key}（{k * base:.2f} Hz）", k * base)
        for key, base in bearing_fault_frequencies(bearing_id).items()
        for k in range(1, harmonics + 1)
    ]
    rows = {label: {} for label, _ in targets}
    for col, name in enumerate(CHANNEL_ZH):
        peaks = envelope_window_peaks(signal[:, col], FS, [(center, tolerance) for _, center in targets], max_freq)
        for (label, _), peak in zip(targets, peaks):
            rows[label][f"{name}峰值频率"] = math.nan if peak.freq_hz is None else round(peak.freq_hz, 2)
            rows[label][f"{name}倍数"] = math.nan if peak.ratio is None else round(peak.ratio, 1)
    return pd.DataFrame(rows).T


def plot_degradation_trends(table: pd.DataFrame, features: Sequence[str], ncols: int = 3, log: bool = False) -> Figure:
    """各特征随寿命进度变化，每个轴承一条线；浅蓝底为训练窗口、浅橙底为测试窗口（取自固定轴承划分）。"""
    scheme = get_split_scheme("fixed_bearing")
    use_chinese_font()
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.2 * nrows), squeeze=False)
    for ax, feature in zip(axes.flat, features):
        for bearing_id, group in table.groupby("bearing_id"):
            meta = get_bearing(bearing_id)
            ax.plot(group["life_progress"] * 100, group[feature], lw=1,
                    label=f"{bearing_id}（{FAILURE_LOCATION_ZH[meta.failure_location]}）")
        ax.axvspan(*(100 * p for p in scheme.train_progress), color="tab:blue", alpha=0.06)
        ax.axvspan(*(100 * p for p in scheme.test_progress), color="tab:orange", alpha=0.08)
        if log:
            ax.set_yscale("log")
        ax.set(title=feature, xlabel="寿命进度 (%)")
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(features):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 5), fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def plot_trend_ranking(trend_corr: pd.Series, top: int = 20) -> Figure:
    """与寿命进度的平均 Spearman 相关系数绝对值最大的若干特征。"""
    use_chinese_font()
    ranked = trend_corr.reindex(trend_corr.abs().sort_values(ascending=False).index).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(ranked) + 1))
    ax.barh(ranked.index, ranked.values, color=np.where(ranked.values >= 0, "tab:red", "tab:blue"))
    ax.axvline(0, color="black", lw=0.8)
    ax.set(title=f"与寿命进度的 Spearman 相关（各轴承平均，前 {len(ranked)} 个）", xlabel="相关系数", xlim=(-1, 1))
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(corr: pd.DataFrame, title: str = "特征相关系数（|Pearson|）") -> Figure:
    use_chinese_font()
    n = len(corr)
    fig, ax = plt.subplots(figsize=(0.24 * n + 3, 0.24 * n + 2))
    im = ax.imshow(corr.to_numpy(), cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.03)
    ax.set_xticks(range(n), corr.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(n), corr.index, fontsize=6)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def pca_explained_variance(table: pd.DataFrame, features: Sequence[str]) -> np.ndarray:
    """对标准化后的特征做全量 PCA，返回各主成分的解释方差比例。"""
    x = StandardScaler().fit_transform(table[list(features)].to_numpy(dtype=np.float64))
    return PCA().fit(x).explained_variance_ratio_


def plot_pca_variance(curves: dict[str, np.ndarray], thresholds: Sequence[float] = (0.9, 0.95)) -> Figure:
    """各组特征 PCA 的累计解释方差曲线，curves 为 {名称: 解释方差比例}。"""
    use_chinese_font()
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, ratio in curves.items():
        cumulative = np.cumsum(ratio)
        ax.plot(range(1, len(ratio) + 1), cumulative, marker=".", label=name)
    for th in thresholds:
        ax.axhline(th, color="gray", ls="--", lw=0.8)
        ax.text(ax.get_xlim()[1], th, f" {th:.0%}", va="center", fontsize=8)
    ax.set(title="PCA 累计解释方差", xlabel="主成分个数", ylabel="累计解释方差比例", ylim=(0, 1.02))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig
