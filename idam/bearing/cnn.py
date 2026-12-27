"""1D-CNN 失效部位分类：把快照切成 2 × 2560 的原始片段，逐段分类后在快照内投票。

诊断智能体用 CnnFailureLocationClassifier.load 加载训练好的模型，对原始快照调用 predict，得到失效部位、
置信度与四类概率，输出格式与 idam.bearing.classifier.FailureLocationClassifier.predict 相同。
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from idam.bearing.dataset import check_bearing_data
from idam.bearing.metadata import FAILURE_LOCATIONS
from idam.bearing.splits import SplitScheme, build_split_table

SEGMENT_LENGTH = 2560  # 0.1 s
BASELINE_COLUMNS = ("h_rms", "v_rms")  # 健康基线中水平、竖直通道的 RMS，列名同 compute_health_baselines
MODEL_NAME = "cnn1d"


def cnn_snapshot_table(data_root: str | Path, scheme: SplitScheme, val_fraction: float = 0.2) -> pd.DataFrame:
    """1D-CNN 的训练、验证、测试快照，subset 列取 "train" / "val" / "test"，不提取特征。

    快照与随机森林 / SVM 基线完全相同（build_split_table）：train 与 val 合起来是划分方案的训练子集，
    test 是测试子集。每个训练轴承训练窗口中时间最晚的 val_fraction（四舍五入，至少留 1 个训练快照）
    改为 val，只用于选最优 epoch，测试快照不参与训练和模型选择。
    """
    if not 0 <= val_fraction < 1:
        raise ValueError(f"验证比例应在 [0, 1) 内，实际为 {val_fraction}")
    table = build_split_table(data_root, scheme, with_features=False)
    train = table[table["subset"] == "train"]
    for _, rows in train.groupby("bearing_id"):
        n_val = min(int(val_fraction * len(rows) + 0.5), len(rows) - 1)
        if n_val > 0:
            table.loc[rows.sort_values("snapshot_index").index[-n_val:], "subset"] = "val"
    return table


def load_signals(data_root: str | Path, snapshots: pd.DataFrame) -> list[np.ndarray]:
    """按 snapshots 的 bearing_id、snapshot_index 列读取原始快照，每个形状 (点数, 2)，与 load_snapshot 相同。

    每个轴承只检查一次目录（check_bearing_data），避免长寿命轴承逐个快照重复扫描目录。
    """
    bearing_ids = list(dict.fromkeys(snapshots["bearing_id"]))
    paths = dict(zip(bearing_ids, check_bearing_data(data_root, bearing_ids)))
    return [
        pd.read_csv(paths[b][int(i)]).to_numpy(dtype=np.float64)
        for b, i in zip(snapshots["bearing_id"], snapshots["snapshot_index"])
    ]


def segment_snapshot(signal: np.ndarray, segment_length: int = SEGMENT_LENGTH, stride: int | None = None) -> np.ndarray:
    """把形状 (点数, 2) 的快照切成形状 (段数, 2, segment_length) 的片段。

    第 k 段从第 k × stride 个点开始，stride 默认等于 segment_length（不重叠）；末尾不足一段的点丢弃。
    """
    stride = segment_length if stride is None else stride
    n_points = signal.shape[0]
    if n_points < segment_length:
        raise ValueError(f"快照只有 {n_points} 个点，不足一个 {segment_length} 点的片段")
    starts = range(0, n_points - segment_length + 1, stride)
    return np.stack([signal[s:s + segment_length].T for s in starts])


def vote(segment_proba: np.ndarray, snapshot_ids) -> np.ndarray:
    """快照内投票：对同一快照各片段的 softmax 概率取平均。

    snapshot_ids[k] 为第 k 段所属快照的编号（0 ~ 快照数 − 1），返回形状 (快照数, 类别数)，第 i 行为快照 i。
    与多数投票相比，平均概率不会出现平票，结果仍是和为 1 的概率，可直接作为置信度。
    """
    ids = np.asarray(snapshot_ids)
    n_snapshots = ids.max() + 1
    total = np.zeros((n_snapshots, segment_proba.shape[1]))
    np.add.at(total, ids, segment_proba)
    return total / np.bincount(ids, minlength=n_snapshots)[:, None]


def _conv_block(c_in: int, c_out: int, kernel: int, stride: int = 1, padding: int = 1, pool: bool = True) -> nn.Sequential:
    layers = [nn.Conv1d(c_in, c_out, kernel, stride, padding), nn.BatchNorm1d(c_out), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool1d(2))
    return nn.Sequential(*layers)


class Cnn1d(nn.Module):
    """输入 (批大小, 2, 片段点数) 的原始双通道片段，输出每类一个 logit。

    参照 WDCNN：第一层用 64 点宽卷积核、步长 8，直接在原始波形上提取冲击类特征并压缩时间轴；之后 4 层
    3 点卷积逐级加深通道。前 4 层卷积后各接一个 2 倍最大池化，最后全局平均池化、Dropout、全连接。
    2560 点片段的时间轴依次为 320 → 160 → 80 → 40 → 20 → 1。片段至少 128 个点。
    """

    def __init__(self, n_classes: int, dropout: float = 0.5, in_channels: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(in_channels, 16, kernel=64, stride=8, padding=28),
            _conv_block(16, 32, kernel=3),
            _conv_block(32, 64, kernel=3),
            _conv_block(64, 64, kernel=3),
            _conv_block(64, 64, kernel=3, pool=False),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(64, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def _as_list(bearing_ids: str | Sequence[str], n: int) -> list[str]:
    ids = [bearing_ids] * n if isinstance(bearing_ids, str) else list(bearing_ids)
    if len(ids) != n:
        raise ValueError(f"轴承编号有 {len(ids)} 个，快照有 {n} 个")
    return ids


class CnnFailureLocationClassifier:
    """原始快照 → 失效部位与置信度。

    每个快照两通道先分别除以所属轴承健康基线的 RMS，再按 stride 切成 segment_length 点的片段，
    逐段过网络得到 softmax 概率，在快照内取平均（vote）。网络只输出训练中出现过的类别（classes），
    其余失效部位的概率为 0。网络权重、classes、健康基线与切片参数一起保存。
    """

    def __init__(
        self,
        classes: Sequence[str],
        baselines: pd.DataFrame,
        segment_length: int = SEGMENT_LENGTH,
        stride: int | None = None,
        dropout: float = 0.5,
    ):
        unknown = sorted(set(classes) - set(FAILURE_LOCATIONS))
        if unknown:
            raise ValueError(f"未知的失效部位 {unknown}，可选：{', '.join(FAILURE_LOCATIONS)}")
        self.classes = tuple(c for c in FAILURE_LOCATIONS if c in classes)
        self.baselines = self._check_baselines(baselines)
        self.segment_length = segment_length
        self.stride = segment_length if stride is None else stride
        self.dropout = dropout
        self.network = Cnn1d(len(self.classes), dropout)
        self.info: dict = {}  # 训练信息（如最优 epoch），随模型保存

    @staticmethod
    def _check_baselines(baselines: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in BASELINE_COLUMNS if c not in baselines.columns]
        if missing:
            raise KeyError(f"健康基线缺少列：{', '.join(missing)}")
        out = baselines[list(BASELINE_COLUMNS)].astype(np.float64)
        if not (out.to_numpy() > 0).all():
            raise ValueError("健康基线的 RMS 须为正数")
        return out

    @property
    def device(self) -> torch.device:
        return next(self.network.parameters()).device

    def to(self, device: str | torch.device) -> "CnnFailureLocationClassifier":
        self.network.to(device)
        return self

    def class_indices(self, labels: Sequence[str]) -> np.ndarray:
        """失效部位 → 网络输出的类别下标。"""
        return np.array([self.classes.index(label) for label in labels], dtype=np.int64)

    def segments(
        self,
        snapshots: Sequence[np.ndarray],
        bearing_ids: str | Sequence[str],
        baselines: pd.DataFrame | None = None,
        stride: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """返回 (片段, 所属快照编号)：片段形状 (段数, 2, segment_length)、float32，已按健康基线归一化。

        bearing_ids 为每个快照所属轴承（单个字符串表示全部相同）；baselines 用于补充或覆盖保存的健康基线，
        例如在线诊断一个新轴承时传入它自己的基线；stride 默认取预测用的 self.stride，训练时可传入更小的步长。
        """
        ids = _as_list(bearing_ids, len(snapshots))
        table = self.baselines if baselines is None else pd.concat(
            [self.baselines.drop(index=baselines.index, errors="ignore"), self._check_baselines(baselines)]
        )
        missing = sorted(set(ids) - set(table.index))
        if missing:
            raise KeyError(f"缺少健康基线：{', '.join(missing)}")
        rms = table.loc[ids].to_numpy()
        parts = [segment_snapshot(s / r, self.segment_length, stride or self.stride) for s, r in zip(snapshots, rms)]
        snapshot_ids = np.concatenate([np.full(len(p), i) for i, p in enumerate(parts)])
        return np.concatenate(parts).astype(np.float32), snapshot_ids

    @torch.no_grad()
    def predict_segments(self, x: np.ndarray, batch_size: int = 512) -> np.ndarray:
        """片段 → 各训练类别的 softmax 概率，形状 (段数, len(classes))。"""
        self.network.eval()
        device = self.device
        out = [
            torch.softmax(self.network(torch.from_numpy(x[i:i + batch_size]).to(device)).float(), dim=1).cpu().numpy()
            for i in range(0, len(x), batch_size)
        ]
        return np.concatenate(out)

    def predict(
        self,
        snapshots: Sequence[np.ndarray],
        bearing_ids: str | Sequence[str],
        baselines: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """snapshots 为形状 (点数, 2) 的原始快照（水平、竖直通道），每个快照返回一行：
        failure_location、confidence 与四类失效部位的概率 prob_<类别>。"""
        x, snapshot_ids = self.segments(snapshots, bearing_ids, baselines)
        voted = vote(self.predict_segments(x), snapshot_ids)
        full = np.zeros((len(snapshots), len(FAILURE_LOCATIONS)))
        for j, label in enumerate(self.classes):
            full[:, FAILURE_LOCATIONS.index(label)] = voted[:, j]
        best = full.argmax(axis=1)
        out = pd.DataFrame(full, columns=[f"prob_{c}" for c in FAILURE_LOCATIONS])
        out.insert(0, "confidence", full[np.arange(len(full)), best])
        out.insert(0, "failure_location", [FAILURE_LOCATIONS[i] for i in best])
        return out

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": MODEL_NAME,
            "classes": list(self.classes),
            "baselines": {b: [float(v) for v in row] for b, row in zip(self.baselines.index, self.baselines.to_numpy())},
            "segment_length": self.segment_length,
            "stride": self.stride,
            "dropout": self.dropout,
            "info": self.info,
            "state_dict": {k: v.detach().cpu() for k, v in self.network.state_dict().items()},
        }, path)
        return path

    @staticmethod
    def load(path: str | Path, device: str | torch.device = "cpu") -> "CnnFailureLocationClassifier":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or checkpoint.get("model") != MODEL_NAME:
            raise TypeError(f"{path} 不是 CnnFailureLocationClassifier")
        baselines = pd.DataFrame.from_dict(checkpoint["baselines"], orient="index", columns=list(BASELINE_COLUMNS))
        obj = CnnFailureLocationClassifier(
            checkpoint["classes"], baselines, checkpoint["segment_length"], checkpoint["stride"], checkpoint["dropout"]
        )
        obj.network.load_state_dict(checkpoint["state_dict"])
        obj.info = checkpoint["info"]
        return obj.to(device)
