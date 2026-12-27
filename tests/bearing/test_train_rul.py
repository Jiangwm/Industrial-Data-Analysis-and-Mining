"""剩余寿命训练方式：何时按轴承留一，以及诊断某轴承时加载哪个模型。"""

from dataclasses import replace

import pytest

from idam.bearing.splits import get_split_scheme
from idam.bearing.train_rul import plan_folds, predictor_path

CONDITION_1 = ("Bearing1_1", "Bearing1_2", "Bearing1_3", "Bearing1_4", "Bearing1_5")


def test_same_bearings_with_overlapping_windows_leave_one_bearing_out():
    folds = plan_folds(get_split_scheme("within_bearing_time"), (0.20, 1.0), (0.55, 1.0))

    assert [f.held_out for f in folds] == list(CONDITION_1)
    for fold in folds:
        # 预测某个轴承的模型没有见过这个轴承的任何快照
        assert fold.test_bearings == (fold.held_out,)
        assert fold.held_out not in fold.train_bearings
        assert set(fold.train_bearings) == set(CONDITION_1) - {fold.held_out}
    assert len({f.model_file for f in folds}) == len(folds)


def test_same_bearings_with_separate_windows_train_one_model():
    # 训练 20%~55%、测试 55%~100%：区间左开右闭，不重叠
    folds = plan_folds(get_split_scheme("within_bearing_time"), (0.20, 0.55), (0.55, 1.0))

    assert len(folds) == 1 and folds[0].held_out is None
    assert folds[0].train_bearings == folds[0].test_bearings == CONDITION_1
    assert folds[0].model_file == "model.joblib"


def test_fixed_bearing_split_trains_one_model_on_full_life():
    scheme = get_split_scheme("fixed_bearing")

    folds = plan_folds(scheme, (0.20, 1.0), (0.55, 1.0))

    assert len(folds) == 1 and folds[0].held_out is None
    assert folds[0].train_bearings == scheme.train_bearings
    assert folds[0].test_bearings == scheme.test_bearings


def test_predictor_path_prefers_the_fold_that_held_out_the_bearing(tmp_path):
    (tmp_path / "model_Bearing1_2.joblib").touch()

    assert predictor_path(tmp_path, "Bearing1_2") == tmp_path / "model_Bearing1_2.joblib"
    assert predictor_path(tmp_path, "Bearing3_4") == tmp_path / "model.joblib"


def test_leave_one_out_needs_another_training_bearing():
    scheme = replace(get_split_scheme("within_bearing_time"), train_bearings=("Bearing1_1",), test_bearings=("Bearing1_1",))

    with pytest.raises(ValueError, match="Bearing1_1"):
        plan_folds(scheme, (0.20, 1.0), (0.55, 1.0))
