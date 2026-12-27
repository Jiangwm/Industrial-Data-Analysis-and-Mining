"""剩余寿命预测：归一化预测值换算、PHM Score、区间评估与可保存的预测器。"""

import numpy as np
import pandas as pd
import pytest

from idam.bearing.preprocessing import FeaturePreprocessor
from idam.bearing.rul import MODELS, RUL_NORM_MAX, RulPredictor, phm_score, rul_metrics, rul_minutes

# ---------- 换算：ŷ/(1−ŷ)·Pₜ ----------


def test_rul_minutes_converts_normalized_prediction():
    # 总寿命 100、已运行 40 分钟：归一化剩余寿命 0.6，剩余 60 分钟
    assert rul_minutes(np.array([0.6]), np.array([40]))[0] == pytest.approx(60)
    assert rul_minutes(np.array([0.5]), np.array([40]))[0] == pytest.approx(40)


def test_rul_minutes_clips_prediction_to_0_and_0_99():
    got = rul_minutes(np.array([-0.2, 0.0, 1.0, 1.7]), np.array([10, 10, 10, 10]))
    assert got[0] == 0 and got[1] == 0
    # ŷ ≥ 1 会让分母为 0，截断到 0.99 后为 0.99/0.01·Pₜ
    assert RUL_NORM_MAX == 0.99
    assert got[2] == pytest.approx(99 * 10) and got[3] == pytest.approx(99 * 10)


# ---------- PHM Score ----------


def test_phm_score_is_zero_for_perfect_prediction():
    assert phm_score(np.array([10.0, 20.0]), np.array([10.0, 20.0])) == 0


def test_phm_score_penalizes_late_prediction_more_than_early():
    true = np.array([50.0])
    late = phm_score(true, true + 10)   # 预测比真实多 10 分钟（滞后）：e^(10/10) − 1
    early = phm_score(true, true - 10)  # 预测比真实少 10 分钟（提前）：e^(10/13) − 1
    assert late == pytest.approx(np.e - 1)
    assert early == pytest.approx(np.exp(10 / 13) - 1)
    assert late > early


def test_phm_score_averages_over_snapshots():
    # 滞后 10 分钟与提前 13 分钟的惩罚都是 e − 1
    assert phm_score(np.array([0.0, 0.0]), np.array([10.0, -13.0])) == pytest.approx(np.e - 1)


# ---------- 区间指标 ----------


def test_rul_metrics_reports_rmse_mae_phm_per_interval():
    pred = pd.DataFrame({
        "bearing_id": ["A", "A", "B", "B"],
        "life_progress": [0.60, 0.65, 0.80, 0.90],
        "rul_min": [40.0, 35.0, 20.0, 10.0],
        "rul_pred_min": [44.0, 31.0, 20.0, 10.0],
    })

    m = rul_metrics(pred, [(0.55, 0.70), (0.55, 1.0)])

    low, full = m["55%~70%"], m["55%~100%"]
    assert low["n"] == 2 and full["n"] == 4
    assert low["rmse"] == pytest.approx(4) and low["mae"] == pytest.approx(4)
    assert full["rmse"] == pytest.approx(np.sqrt(32 / 4)) and full["mae"] == pytest.approx(2)
    assert low["phm_score"] == pytest.approx((np.exp(4 / 10) - 1 + np.exp(4 / 13) - 1) / 2)
    assert set(low["per_bearing"]) == {"A"} and set(full["per_bearing"]) == {"A", "B"}
    assert full["per_bearing"]["B"]["rmse"] == 0


def test_rul_metrics_interval_is_left_open_right_closed():
    pred = pd.DataFrame({
        "bearing_id": ["A"] * 2, "life_progress": [0.55, 0.70],
        "rul_min": [10.0, 5.0], "rul_pred_min": [10.0, 5.0],
    })
    assert rul_metrics(pred, [(0.55, 0.70)])["55%~70%"]["n"] == 1


def test_rul_metrics_reports_interval_coverage_when_bounds_given():
    pred = pd.DataFrame({
        "bearing_id": ["A"] * 4, "life_progress": [0.6, 0.7, 0.8, 0.9],
        "rul_min": [40.0, 30.0, 20.0, 10.0], "rul_pred_min": [40.0, 30.0, 20.0, 10.0],
        "rul_lower_min": [35.0, 31.0, 20.0, 0.0], "rul_upper_min": [45.0, 40.0, 25.0, 9.0],
    })
    # 第 2、4 个真实值落在区间外
    assert rul_metrics(pred, [(0.55, 1.0)])["55%~100%"]["interval_coverage"] == pytest.approx(0.5)


# ---------- 预测器 ----------


def synthetic_table(progress: tuple[float, float], n: int = 60, seed: int = 0) -> pd.DataFrame:
    """两个总寿命不同的轴承；h_rms 随寿命进度单调上升，可以据此预测归一化剩余寿命。"""
    rng = np.random.default_rng(seed)
    rows = []
    for bearing_id, life in {"Bearing1_1": 100, "Bearing1_2": 200}.items():
        for p in np.linspace(*progress, n):
            index = max(int(round(p * life)), 1)
            rows.append({
                "bearing_id": bearing_id, "snapshot_index": index, "life_progress": index / life,
                "rul_min": life - index, "rul_norm": (life - index) / life,
                "h_rms": 1 + 4 * p + rng.normal(scale=0.05), "v_rms": rng.normal(scale=0.1),
            })
    return pd.DataFrame(rows)


@pytest.fixture(params=MODELS)
def fitted(request):
    train = synthetic_table((0.2, 0.55))
    pre = FeaturePreprocessor(corr_threshold=0.95, pca_variance=None).fit(train)
    return RulPredictor.create(request.param, pre, {"n_estimators": 60, "random_state": 0}).fit(train)


def test_predict_gives_point_estimate_and_interval_in_minutes(fitted):
    test = synthetic_table((0.5, 0.6), n=20, seed=1)  # 树模型不外推，测试点贴近训练范围

    pred = fitted.predict(test)

    assert len(pred) == len(test)
    assert (pred["rul_pred_min"] >= 0).all()
    assert (pred["rul_lower_min"] <= pred["rul_pred_min"]).all()
    assert (pred["rul_pred_min"] <= pred["rul_upper_min"]).all()
    assert (pred["rul_upper_min"] - pred["rul_lower_min"] > 0).any()
    # 点估计与 ŷ 的换算一致，且大致准确：平均误差小于最长寿命的 20%
    assert np.allclose(pred["rul_pred_min"], rul_minutes(pred["rul_norm_pred"], test["snapshot_index"]))
    assert (pred["rul_pred_min"] - test["rul_min"]).abs().mean() < 0.2 * 200


def test_saved_predictor_reloads_with_identical_predictions(fitted, tmp_path):
    test = synthetic_table((0.55, 0.9), n=10, seed=1)

    loaded = RulPredictor.load(fitted.save(tmp_path / "model.joblib"))

    pd.testing.assert_frame_equal(loaded.predict(test), fitted.predict(test))
    assert loaded.model_name == fitted.model_name


def test_predict_new_bearing_with_its_own_health_baseline():
    train = synthetic_table((0.2, 0.55))
    # 训练轴承的健康基线都取 1，归一化后特征不变
    ones = pd.DataFrame(1.0, index=["Bearing1_1", "Bearing1_2"], columns=["h_rms", "v_rms"])
    pre = FeaturePreprocessor(corr_threshold=0.95, pca_variance=None, baselines=ones).fit(train)
    predictor = RulPredictor.create("random_forest", pre, {"n_estimators": 60, "random_state": 0}).fit(train)
    # 新轴承 Bearing1_3：信号与健康基线都是 Bearing1_1 的 2 倍，相对基线的变化相同
    known = synthetic_table((0.5, 0.55), n=5, seed=1).query("bearing_id == 'Bearing1_1'")
    new = known.assign(bearing_id="Bearing1_3", h_rms=known["h_rms"] * 2, v_rms=known["v_rms"] * 2)

    with pytest.raises(KeyError, match="Bearing1_3"):
        predictor.predict(new)
    pred = predictor.predict(new, baselines=pd.DataFrame(2.0, index=["Bearing1_3"], columns=["h_rms", "v_rms"]))
    pd.testing.assert_frame_equal(pred, predictor.predict(known))


def test_create_rejects_unknown_model():
    with pytest.raises(KeyError, match="svm"):
        RulPredictor.create("svm", FeaturePreprocessor(corr_threshold=0.95), {})
