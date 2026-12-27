"""轴承失效部位分类器：可保存、可加载，对新的快照特征给出失效部位与置信度。"""

import numpy as np
import pandas as pd
import pytest

from idam.bearing.classifier import FailureLocationClassifier, accuracy_over_progress
from idam.bearing.metadata import FAILURE_LOCATIONS
from idam.bearing.preprocessing import FeaturePreprocessor

# 每个轴承一类失效部位，特征按类别分开：外圈 h_rms 大、保持架 v_kurtosis 大、复合两者都中等
BEARINGS = {"Bearing1_1": "outer_race", "Bearing1_4": "cage", "Bearing1_5": "compound"}
CENTERS = {"outer_race": (5.0, 3.0), "cage": (1.0, 8.0), "compound": (3.0, 5.5)}


def synthetic_table(progress: tuple[float, float], n: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for bearing_id, location in BEARINGS.items():
        rms, kurt = CENTERS[location]
        for i, p in enumerate(np.linspace(*progress, n), start=1):
            rows.append({
                "bearing_id": bearing_id, "snapshot_index": i, "life_progress": p,
                "failure_location": location,
                "h_rms": rms + rng.normal(scale=0.3), "v_kurtosis": kurt + rng.normal(scale=0.3),
                "v_spec_entropy": rng.normal(0.8, 0.02),
            })
    return pd.DataFrame(rows)


@pytest.fixture
def fitted():
    train = synthetic_table((0.2, 0.55))
    pre = FeaturePreprocessor(corr_threshold=0.95, pca_variance=None).fit(train)
    return FailureLocationClassifier.create("random_forest", pre, {"n_estimators": 50, "random_state": 0}).fit(train)


def test_predict_gives_failure_location_and_confidence(fitted):
    test = synthetic_table((0.55, 0.70), n=10, seed=1)

    pred = fitted.predict(test)

    assert len(pred) == len(test)
    assert (pred["failure_location"] == test["failure_location"]).mean() > 0.9
    assert pred["confidence"].between(0, 1).all()
    prob_cols = [f"prob_{c}" for c in FAILURE_LOCATIONS]
    # 四类失效部位都有概率列；训练集中没有的内圈概率为 0
    assert np.allclose(pred[prob_cols].sum(axis=1), 1)
    assert (pred["prob_inner_race"] == 0).all()
    assert np.allclose(pred["confidence"], pred[prob_cols].max(axis=1))


def test_saved_classifier_reloads_with_identical_predictions(fitted, tmp_path):
    test = synthetic_table((0.55, 0.70), n=10, seed=1)

    loaded = FailureLocationClassifier.load(fitted.save(tmp_path / "model.joblib"))

    pd.testing.assert_frame_equal(loaded.predict(test), fitted.predict(test))
    assert loaded.model_name == "random_forest"


@pytest.mark.parametrize("name", ["random_forest", "svm"])
def test_both_models_learn_separable_classes(name):
    train = synthetic_table((0.2, 0.55))
    test = synthetic_table((0.55, 0.70), n=10, seed=1)
    pre = FeaturePreprocessor(corr_threshold=0.95, pca_variance=None).fit(train)

    clf = FailureLocationClassifier.create(name, pre, {"random_state": 0}).fit(train)

    assert (clf.predict(test)["failure_location"] == test["failure_location"]).mean() > 0.9


def test_unknown_model_name_is_reported(fitted):
    with pytest.raises(KeyError, match="xgboost"):
        FailureLocationClassifier.create("xgboost", fitted.preprocessor, {})


def test_predict_on_unseen_bearing_with_its_health_baseline():
    train = synthetic_table((0.2, 0.55))
    features = ["h_rms", "v_kurtosis", "v_spec_entropy"]
    # 训练轴承的健康基线都取 1，归一化后特征不变，类别仍可分
    ones = pd.DataFrame(1.0, index=list(BEARINGS), columns=features)
    pre = FeaturePreprocessor(corr_threshold=0.95, pca_variance=None, baselines=ones).fit(train)
    clf = FailureLocationClassifier.create("random_forest", pre, {"n_estimators": 50, "random_state": 0}).fit(train)
    # 新轴承 Bearing1_2：信号是外圈轴承 Bearing1_1 的 2 倍，健康基线也是 2 倍，相对基线的变化相同
    new = synthetic_table((0.55, 0.70), n=10, seed=1).query("bearing_id == 'Bearing1_1'").assign(bearing_id="Bearing1_2")
    new[features] *= 2

    with pytest.raises(KeyError, match="Bearing1_2"):
        clf.predict(new)
    # 在线诊断时，新轴承的健康基线由它自己前 10% 寿命进度的快照得到（compute_health_baselines）
    pred = clf.predict(new, baselines=pd.DataFrame(2.0, index=["Bearing1_2"], columns=features))
    assert (pred["failure_location"] == "outer_race").mean() > 0.9


def test_accuracy_over_progress_bins_snapshots_by_life_progress():
    predictions = pd.DataFrame({
        "bearing_id": ["A"] * 4 + ["B"] * 4,
        "life_progress": [0.55, 0.58, 0.61, 0.69] * 2,
        "correct": [True, False, True, True, True, True, False, True],
    })

    curve = accuracy_over_progress(predictions, edges=(0.55, 0.60, 0.65, 0.70))

    # 第一箱包含左端点 0.55；(0.55, 0.60]：A 1/2、B 2/2；(0.60, 0.65]：A 1/1、B 0/1；(0.65, 0.70]：都对
    assert curve["n"].tolist() == [4, 2, 2]
    assert curve["progress_lo"].tolist() == [0.55, 0.60, 0.65]
    assert curve["accuracy"].tolist() == [0.75, 0.5, 1.0]
    assert curve["A"].tolist() == [0.5, 1.0, 1.0]
    assert curve["B"].tolist() == [1.0, 0.0, 1.0]
