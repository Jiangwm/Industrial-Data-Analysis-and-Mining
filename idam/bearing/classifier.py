"""轴承失效部位分类器：特征预处理器 + 随机森林 / SVM，可整体保存与加载。

诊断智能体加载保存的模型后，对新快照的特征表调用 predict，得到失效部位与置信度。
"""

from collections.abc import Callable, Sequence
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from idam.bearing.metadata import FAILURE_LOCATIONS
from idam.bearing.preprocessing import FeaturePreprocessor


def _random_forest(params: dict) -> ClassifierMixin:
    # 超参数取自 configs/bearing.toml 的 [classifier.random_forest]，这里只固定不需要调的部分
    return RandomForestClassifier(**({"class_weight": "balanced", "n_jobs": -1} | params))


def _svm(params: dict) -> ClassifierMixin:
    # 超参数取自 [classifier.svm]。概率由 Platt 缩放（sigmoid 校准）得到，作为置信度；
    # scikit-learn 1.9 起不再推荐 SVC(probability=True)
    svc = SVC(**({"kernel": "rbf", "class_weight": "balanced"} | params))
    return CalibratedClassifierCV(svc, method="sigmoid", ensemble=False)


_BUILDERS: dict[str, Callable[[dict], ClassifierMixin]] = {"random_forest": _random_forest, "svm": _svm}
MODELS = tuple(_BUILDERS)


def probability_frame(proba: np.ndarray, classes: Sequence[str], index: pd.Index | None = None) -> pd.DataFrame:
    """各训练类别的概率 → 预测表：failure_location、confidence 与四类失效部位的概率 prob_<类别>。

    proba 的第 j 列为 classes[j] 的概率，classes 之外的失效部位概率记为 0；failure_location 取概率最大的
    失效部位，confidence 为它的概率。index 为结果的行索引，默认 0 ~ 行数 − 1。
    FailureLocationClassifier 与 1D-CNN（idam.bearing.cnn）共用，保证两者的输出格式相同。
    """
    full = np.zeros((len(proba), len(FAILURE_LOCATIONS)))
    for j, label in enumerate(classes):
        full[:, FAILURE_LOCATIONS.index(label)] = proba[:, j]
    best = full.argmax(axis=1)
    out = pd.DataFrame(full, columns=[f"prob_{c}" for c in FAILURE_LOCATIONS], index=index)
    out.insert(0, "confidence", full[np.arange(len(full)), best])
    out.insert(0, "failure_location", [FAILURE_LOCATIONS[i] for i in best])
    return out


class FailureLocationClassifier:
    """快照特征表 → 失效部位与置信度。预处理器（含健康基线）与 sklearn 模型一起保存。"""

    def __init__(self, model_name: str, preprocessor: FeaturePreprocessor, model: ClassifierMixin):
        self.model_name = model_name
        self.preprocessor = preprocessor
        self.model = model

    @classmethod
    def create(cls, model_name: str, preprocessor: FeaturePreprocessor, params: dict) -> "FailureLocationClassifier":
        try:
            builder = _BUILDERS[model_name]
        except KeyError:
            raise KeyError(f"未知的分类模型 {model_name!r}，可选：{', '.join(MODELS)}") from None
        return cls(model_name, preprocessor, builder(dict(params)))

    def fit(self, table: pd.DataFrame) -> "FailureLocationClassifier":
        """table 为训练快照的特征表，标签取 failure_location 列。预处理器须已拟合。"""
        self.model.fit(self.preprocessor.transform(table), table["failure_location"].to_numpy())
        return self

    def predict(self, table: pd.DataFrame, baselines: pd.DataFrame | None = None) -> pd.DataFrame:
        """返回与 table 同行的 DataFrame：failure_location、confidence 与四类失效部位的概率 prob_<类别>。

        训练集中没有出现的类别概率为 0。baselines 用于传入新轴承的健康基线，见 FeaturePreprocessor.prepare。
        """
        proba = self.model.predict_proba(self.preprocessor.transform(table, baselines))
        return probability_frame(proba, self.model.classes_, table.index)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: str | Path) -> "FailureLocationClassifier":
        obj = joblib.load(path)
        if not isinstance(obj, FailureLocationClassifier):
            raise TypeError(f"{path} 不是 FailureLocationClassifier")
        return obj


def accuracy_over_progress(predictions: pd.DataFrame, edges: Sequence[float]) -> pd.DataFrame:
    """按寿命进度分箱统计准确率；第一箱包含左端点，即 [edges[0], edges[1]]，其余为 (edges[i], edges[i+1]]。

    predictions 需含 bearing_id、life_progress、correct（bool）列。返回每箱一行：
    progress_lo、progress_hi、n（快照数）、accuracy（全部测试轴承），以及每个轴承一列的准确率（无快照时为 NaN）。
    """
    bins = pd.cut(predictions["life_progress"], bins=list(edges), right=True, include_lowest=True)
    overall = predictions.groupby(bins, observed=False)["correct"].agg(["size", "mean"])
    per_bearing = predictions.groupby([bins, "bearing_id"], observed=False)["correct"].mean().unstack()
    curve = pd.DataFrame({
        "progress_lo": list(edges[:-1]),
        "progress_hi": list(edges[1:]),
        "n": overall["size"].to_numpy(),
        "accuracy": overall["mean"].to_numpy(),
    })
    for bearing_id in per_bearing.columns:
        curve[bearing_id] = per_bearing[bearing_id].to_numpy()
    return curve
