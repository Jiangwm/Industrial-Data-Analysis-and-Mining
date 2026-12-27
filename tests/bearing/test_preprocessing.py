"""S1 轴承部分：健康基线归一化与可保存的特征预处理器。"""

import numpy as np
import pandas as pd
import pytest

from idam.bearing.dataset import build_snapshot_table
from idam.bearing.preprocessing import FeaturePreprocessor, compute_health_baselines, normalize_by_baseline

N = 256
NOISE = np.random.default_rng(0).normal(size=(2, N))


def growing_noise(i: int):
    """第 i 个快照为固定噪声乘以 i：RMS、峰值等幅值特征与 i 成正比，峭度等形状特征不变。"""
    return NOISE[0] * i, NOISE[1] * i


def test_health_baseline_is_mean_of_first_10_percent(data_root, write_bearing):
    write_bearing("Bearing1_5", signal=growing_noise)  # 52 个快照，前 10% 为第 1~5 个

    baselines = compute_health_baselines(data_root, ["Bearing1_5"])
    first = build_snapshot_table(data_root, ["Bearing1_5"], progress=(0.0, 1.0)).iloc[0]

    # 第 1~5 个快照的 RMS 为 1~5 倍的第 1 个，均值为 3 倍
    assert baselines.loc["Bearing1_5", "h_rms"] == pytest.approx(3 * first["h_rms"])
    assert baselines.loc["Bearing1_5", "v_kurtosis"] == pytest.approx(first["v_kurtosis"])


def test_normalized_features_are_multiples_of_health_baseline(data_root, write_bearing):
    write_bearing("Bearing1_5", signal=growing_noise)
    table = build_snapshot_table(data_root, ["Bearing1_5"], progress=(0.0, 1.0))
    baselines = compute_health_baselines(data_root, ["Bearing1_5"])

    normalized = normalize_by_baseline(table, baselines).set_index("snapshot_index")

    assert normalized.loc[30, "h_rms"] == pytest.approx(10.0)  # 30 / 3
    assert normalized.loc[3, "v_peak"] == pytest.approx(1.0)
    assert normalized.loc[30, "h_kurtosis"] == pytest.approx(1.0)  # 形状不变
    # 均值、偏度有正有负，相除没有意义，改为与健康基线的差
    assert normalized.loc[30, "h_mean"] == pytest.approx(table.set_index("snapshot_index").loc[30, "h_mean"] - 3 * table.iloc[0]["h_mean"])
    # 标签列保持不变
    assert normalized.loc[30, "rul_min"] == 22 and normalized.loc[30, "bearing_id"] == "Bearing1_5"


def test_normalization_requires_baseline_for_every_bearing(data_root, write_bearing):
    write_bearing("Bearing1_5", signal=growing_noise)
    table = build_snapshot_table(data_root, ["Bearing1_5"], progress=(0.0, 1.0))
    baselines = compute_health_baselines(data_root, ["Bearing1_5"]).rename(index={"Bearing1_5": "Bearing1_1"})

    with pytest.raises(KeyError, match="Bearing1_5"):
        normalize_by_baseline(table, baselines)


def synthetic_table(n: int = 200) -> pd.DataFrame:
    """两条轴承的合成特征表：h_rms 随寿命进度单调增长，h_peak 是它的倍数（完全相关），
    v_kurtosis 为独立噪声，v_std 为常数。"""
    rng = np.random.default_rng(1)
    progress = np.tile(np.linspace(0.2, 0.55, n // 2), 2)
    rms = 1 + 4 * progress + rng.normal(scale=0.05, size=n)
    return pd.DataFrame({
        "bearing_id": ["Bearing1_1"] * (n // 2) + ["Bearing1_2"] * (n // 2),
        "snapshot_index": np.arange(n),
        "life_progress": progress,
        "h_rms": rms,
        "h_peak": 3 * rms,
        "v_kurtosis": rng.normal(3, 0.3, size=n),
        "v_std": np.full(n, 2.0),
    })


def test_preprocessor_drops_constant_and_redundant_features():
    table = synthetic_table()

    pre = FeaturePreprocessor(corr_threshold=0.95, pca_variance=None).fit(table)

    assert "v_std" not in pre.selected_features
    assert "v_kurtosis" in pre.selected_features
    # h_rms 与 h_peak 完全相关，只保留一个
    assert len({"h_rms", "h_peak"} & set(pre.selected_features)) == 1
    out = pre.transform(table)
    assert out.shape == (len(table), 2)
    assert np.allclose(out.mean(axis=0), 0, atol=1e-9) and np.allclose(out.std(axis=0), 1)


def test_preprocessor_pca_keeps_requested_variance():
    table = synthetic_table()

    pre = FeaturePreprocessor(corr_threshold=0.999, pca_variance=0.6).fit(table)

    explained = pre.explained_variance_ratio
    assert explained.sum() >= 0.6
    assert pre.transform(table).shape == (len(table), len(explained))
    assert pre.output_names == [f"pc{i}" for i in range(1, len(explained) + 1)]


def test_saved_preprocessor_reloads_with_identical_output(tmp_path):
    table = synthetic_table()
    pre = FeaturePreprocessor(corr_threshold=0.95, pca_variance=0.9).fit(table)

    path = pre.save(tmp_path / "preprocessor.joblib")
    loaded = FeaturePreprocessor.load(path)

    assert loaded.selected_features == pre.selected_features
    assert np.array_equal(loaded.transform(table), pre.transform(table))


def test_transform_reports_missing_selected_feature():
    table = synthetic_table()
    pre = FeaturePreprocessor(corr_threshold=0.95, pca_variance=None).fit(table)

    with pytest.raises(KeyError, match="v_kurtosis"):
        pre.transform(table.drop(columns="v_kurtosis"))


def test_preprocessor_with_baselines_removes_bearing_scale(data_root, write_bearing):
    # 两个轴承信号形状相同，Bearing1_4 的幅值整体是 Bearing1_1 的 10 倍
    write_bearing("Bearing1_1", n_snapshots=123, signal=growing_noise)
    write_bearing("Bearing1_4", n_snapshots=122, signal=lambda i: tuple(10 * s for s in growing_noise(i)))
    ids = ["Bearing1_1", "Bearing1_4"]
    table = build_snapshot_table(data_root, ids, progress=(0.2, 0.55))
    baselines = compute_health_baselines(data_root, ids)

    # 合成信号的幅值特征彼此完全相关，阈值设为 1.01 以保留全部非常数特征
    plain = FeaturePreprocessor(corr_threshold=1.01, pca_variance=None).fit(table)
    normalized = FeaturePreprocessor(corr_threshold=1.01, pca_variance=None, baselines=baselines).fit(table)

    rms = table["h_rms"]
    assert rms[table["bearing_id"] == "Bearing1_4"].min() > rms[table["bearing_id"] == "Bearing1_1"].max()
    # 归一化后，两个轴承同一快照序号的 RMS 倍数相同（两者前 10% 都是第 1~12 个快照）
    out = pd.DataFrame(normalized.transform(table), columns=normalized.output_names)
    out[["bearing_id", "snapshot_index"]] = table[["bearing_id", "snapshot_index"]].to_numpy()
    pivot = out.pivot(index="snapshot_index", columns="bearing_id", values="h_rms").dropna()
    assert np.allclose(pivot["Bearing1_1"], pivot["Bearing1_4"])
    assert normalized.summary()["baseline_normalized"] and not plain.summary()["baseline_normalized"]


def test_preprocessor_accepts_baselines_for_unseen_bearing(data_root, write_bearing):
    write_bearing("Bearing1_1", n_snapshots=123, signal=growing_noise)
    write_bearing("Bearing1_4", n_snapshots=122, signal=lambda i: tuple(10 * s for s in growing_noise(i)))
    train = build_snapshot_table(data_root, ["Bearing1_1"], progress=(0.2, 0.55))
    pre = FeaturePreprocessor(corr_threshold=1.01, pca_variance=None,
                              baselines=compute_health_baselines(data_root, ["Bearing1_1"])).fit(train)
    new = build_snapshot_table(data_root, ["Bearing1_4"], progress=(0.2, 0.55))

    with pytest.raises(KeyError, match="Bearing1_4"):
        pre.transform(new)
    # 在线诊断时，新轴承的健康基线由它自己的前 10% 快照得到，随 transform 传入
    new_baselines = compute_health_baselines(data_root, ["Bearing1_4"])
    assert pre.transform(new, baselines=new_baselines).shape == (len(new), len(pre.output_names))
    prepared = pre.prepare(new, baselines=new_baselines).set_index("snapshot_index")
    # 幅值是 Bearing1_1 的 10 倍，但相对各自健康基线的倍数相同：第 30 个快照为 30 / mean(1~12) = 30 / 6.5
    assert prepared.loc[30, "h_rms"] == pytest.approx(30 / 6.5)
    assert pre.prepare(train).set_index("snapshot_index").loc[30, "h_rms"] == pytest.approx(30 / 6.5)
