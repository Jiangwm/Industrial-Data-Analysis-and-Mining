"""轴承与 NEU 分类模型共用的评估指标。"""

import numpy as np
import pytest

from idam.evaluation import classification_metrics


def test_macro_f1_averages_only_classes_present_in_test_set():
    names = ["a", "b", "c", "d"]
    y_true = [0, 0, 2, 2, 3, 3]  # 测试集中没有 b
    y_pred = [0, 0, 2, 3, 3, 3]

    metrics = classification_metrics(y_true, y_pred, names)

    # a 的 F1 = 1，c 的 F1 = 2/3，d 的 F1 = 0.8；b 不参与平均
    assert metrics["macro_f1"] == pytest.approx((1 + 2 / 3 + 0.8) / 3)
    assert metrics["macro_f1_classes"] == ["a", "c", "d"]
    assert metrics["accuracy"] == pytest.approx(5 / 6)
    assert np.asarray(metrics["confusion_matrix"]).shape == (4, 4)
    assert metrics["per_class"]["b"]["support"] == 0
