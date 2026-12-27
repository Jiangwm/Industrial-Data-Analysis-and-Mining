"""RNN / LSTM 的输入：同一轴承连续 seq_len（默认 10）个快照的特征序列；以及基于它的失效部位分类器与剩余寿命预测器。

序列按终点快照命名：终点为某轴承第 t 个快照的序列，输入为该轴承第 t−seq_len+1 … t 个快照的特征
（特征预处理器的输出，即健康基线归一化、相关筛选、PCA 之后的主成分），标签取终点快照的失效部位或归一化剩余寿命。

- 序列只在一个轴承内构造，快照序号必须连续。从终点往前逐个找序号少 1 的同一轴承快照，找不到时停止。
  快照特征表不必排好序，预测器先按 (bearing_id, snapshot_index) 排序。
- 在线诊断第 t 个快照时，它之前的快照都已采集，所以序列的输入可以早于终点所在的寿命进度窗口；
  训练、验证、测试的终点（即标签）只取各自窗口内的快照。
- 可用的快照不足 seq_len 个时（轴承开头、调用方只传入最近几个快照、快照序号中断），用找到的最早一个快照
  在前面补齐，仍然给出预测，等价于假设更早的快照与它相同。现有训练序列都有完整的 seq_len 个快照，网络没有
  见过补齐的序列：快照越少准确率越低，置信度却基本不变。所以 predict 的输出带 n_history 列（序列中真实快照的
  个数），调用方据此判断结果是否可靠；训练脚本把只用最近几个快照时的测试结果写入 history_check.csv。
- 终点可以是抽样后的快照（训练轴承超过快照上限时等间隔抽取），输入仍取抽样前的连续快照（history_table）。

诊断智能体用 SequenceFailureLocationClassifier.load / SequenceRulPredictor.load 加载模型后，传入某轴承最近的
快照特征表调用 predict，输出的列分别为 FailureLocationClassifier.predict、RulPredictor.predict 的列加上 n_history。
"""

from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from idam.bearing.classifier import probability_frame
from idam.bearing.dataset import build_snapshot_table
from idam.bearing.metadata import FAILURE_LOCATIONS, get_bearing
from idam.bearing.preprocessing import FeaturePreprocessor
from idam.bearing.rul import DEFAULT_QUANTILES, RUL_NORM_MAX, rul_minutes
from idam.bearing.splits import SplitScheme, build_split_table, mark_validation

SEQ_LEN = 10
HISTORY = "history"  # 只作为序列输入、不作为终点的快照在 subset 列中的取值
HISTORY_CHECK = (5, 3, 1)  # 除 seq_len 外，history_check.csv 评估的历史快照数
_KEYS = ["bearing_id", "snapshot_index"]
_CELLS: dict[str, type[nn.RNNBase]] = {"rnn": nn.RNN, "lstm": nn.LSTM}
CELLS = tuple(_CELLS)


def _snapshot_keys(table: pd.DataFrame) -> list[tuple[str, int]]:
    missing = [c for c in _KEYS if c not in table.columns]
    if missing:
        raise KeyError(f"快照特征表缺少列：{', '.join(missing)}")
    return list(zip(table["bearing_id"], map(int, table["snapshot_index"])))


def sort_snapshots(table: pd.DataFrame) -> pd.DataFrame:
    """按 (bearing_id, snapshot_index) 稳定排序的快照特征表，行标签不变；已排好序时原样返回。

    Raises:
        ValueError: table 没有任何快照。
        KeyError: table 缺少 bearing_id 或 snapshot_index 列。
    """
    if len(table) == 0:
        raise ValueError("快照特征表为空，无法构造序列：至少需要终点快照本身")
    keys = _snapshot_keys(table)
    if all(a <= b for a, b in zip(keys, keys[1:])):
        return table
    return table.sort_values(_KEYS, kind="stable")


def sequence_windows(table: pd.DataFrame, seq_len: int = SEQ_LEN, ends=None, max_history: int | None = None) -> np.ndarray:
    """每个序列终点的输入快照在 table 中的行位置（0 ~ len(table) − 1），形状 (终点数, seq_len)，每行从早到晚。

    ends 为作为终点的行标签（table.index 中的值），默认 table 的每一行。终点为第 t 个快照时，序列为同一轴承
    第 t−seq_len+1 … t 个快照；从 t 往前只取 table 中序号连续的一段，不足 seq_len 个时用这一段最早的快照补齐。
    max_history 不为 None 时，往前最多取 max_history 个快照（含终点），其余同样补齐，等价于调用方只传入最近
    max_history 个快照，用于评估短历史的影响。

    Raises:
        ValueError: table 中同一轴承的同一快照出现多次，无法确定序列；max_history 不在 1 ~ seq_len 内。
        KeyError: ends 中有不在 table 行标签中的值。
    """
    limit = seq_len if max_history is None else max_history
    if not 1 <= limit <= seq_len:
        raise ValueError(f"max_history 应在 1 ~ {seq_len} 内，实际为 {max_history}")
    keys = _snapshot_keys(table)
    position: dict[tuple[str, int], int] = {}
    for pos, key in enumerate(keys):
        if key in position:
            raise ValueError(f"快照 {key[0]} 第 {key[1]} 个在表中出现多次，无法确定序列")
        position[key] = pos
    if ends is None:
        end_positions = np.arange(len(keys))
    else:
        end_positions = table.index.get_indexer(pd.Index(ends))
        if (end_positions < 0).any():
            raise KeyError("ends 中有不在快照特征表行标签中的值")
    windows = np.empty((len(end_positions), seq_len), dtype=np.int64)
    for row, end in enumerate(end_positions):
        bearing_id, t = keys[end]
        chain = [end]  # 从终点往前
        while len(chain) < limit:
            previous = position.get((bearing_id, t - len(chain)))
            if previous is None:
                break
            chain.append(previous)
        windows[row] = chain[-1:] * (seq_len - len(chain)) + chain[::-1]
    return windows


def history_lengths(windows: np.ndarray) -> np.ndarray:
    """sequence_windows 每一行中真实快照的个数（1 ~ seq_len）；其余位置是补齐用的、重复的最早快照。"""
    # 真实快照的行位置互不相同，补齐的部分与它后面第一个真实快照相同
    return 1 + (np.diff(windows, axis=1) != 0).sum(axis=1)


def n_padded(table: pd.DataFrame, ends=None, seq_len: int = SEQ_LEN) -> int:
    """以 ends 为终点（默认 table 的每一行）的序列中，真实快照不足 seq_len 个、需要补齐的个数。"""
    return int((history_lengths(sequence_windows(table, seq_len, ends)) < seq_len).sum())


def history_check_lengths(seq_len: int = SEQ_LEN) -> list[int]:
    """history_check.csv 评估的历史快照数：seq_len 与 HISTORY_CHECK 中小于它的值，从多到少。"""
    return [seq_len] + [k for k in HISTORY_CHECK if k < seq_len]


def locate_snapshots(table: pd.DataFrame, snapshots: pd.DataFrame) -> pd.Index:
    """table 中与 snapshots 各行同一轴承、同一快照序号的行标签，顺序与 snapshots 相同。

    Raises:
        KeyError: table 中缺少 snapshots 的某个快照。
    """
    labels = dict(zip(_snapshot_keys(table), table.index))
    wanted = _snapshot_keys(snapshots)
    missing = [k for k in wanted if k not in labels]
    if missing:
        raise KeyError(f"快照特征表缺少 {len(missing)} 个快照，如 {missing[0][0]} 第 {missing[0][1]} 个")
    return pd.Index([labels[k] for k in wanted])


def history_table(data_root: str | Path, ends: pd.DataFrame, seq_len: int = SEQ_LEN) -> pd.DataFrame:
    """序列终点 ends（含 bearing_id、snapshot_index 列）所需的连续快照特征表。

    每个轴承取从最早终点往前 seq_len − 1 个快照（不早于第 1 个）到最晚终点之间的全部快照，不受快照上限限制，
    每个快照只出现一次。列与 build_snapshot_table 相同。
    """
    parts = []
    for bearing_id, rows in ends.groupby("bearing_id", sort=False):
        life = get_bearing(bearing_id).lifetime_min
        first = max(int(rows["snapshot_index"].min()) - seq_len + 1, 1)
        last = int(rows["snapshot_index"].max())
        # 寿命进度区间 ((first − 1)/life, last/life] 恰好对应第 first ~ last 个快照
        parts.append(build_snapshot_table(data_root, [bearing_id], progress=((first - 1) / life, last / life)))
    return pd.concat(parts, ignore_index=True)


def sequence_split_table(
    data_root: str | Path, scheme: SplitScheme, seq_len: int = SEQ_LEN, val_fraction: float = 0.2
) -> pd.DataFrame:
    """失效部位分类的序列数据：连续快照特征表，subset 列标明每个快照作为序列终点时的用途。

    终点与随机森林 / SVM 的快照完全相同（build_split_table）：train 与 val 合起来是划分方案的训练快照
    （每个训练轴承最多 train_max_snapshots 个，超过时等间隔抽取），test 是测试快照。每个训练轴承时间最晚的
    val_fraction 训练终点改为 val（mark_validation，同 1D-CNN）。其余快照的 subset 为 HISTORY，只作为
    序列的输入。改用固定轴承划分时只需换 scheme。
    """
    if not 0 <= val_fraction < 1:  # 先检查参数再读取数据
        raise ValueError(f"验证比例应在 [0, 1) 内，实际为 {val_fraction}")
    ends = mark_validation(build_split_table(data_root, scheme, with_features=False), val_fraction)
    duplicated = ends.duplicated(_KEYS)
    if duplicated.any():
        bearing_id, index = ends.loc[duplicated, _KEYS].iloc[0]
        raise ValueError(f"{bearing_id} 第 {index} 个快照同时落在训练和测试窗口中，划分方案的两个窗口不应重叠")
    table = history_table(data_root, ends, seq_len).merge(ends[_KEYS + ["subset"]], on=_KEYS, how="left")
    table["subset"] = table["subset"].fillna(HISTORY)
    return table


class SequenceNet(nn.Module):
    """输入 (批大小, seq_len, 特征数) 的特征序列，RNN（tanh）或 LSTM 依次读入各快照，取最后一个快照处的隐状态，
    经 Dropout 与全连接输出 n_outputs 个值（分类为每类一个 logit，回归为 1 个归一化剩余寿命）。"""

    def __init__(
        self, cell: str, n_inputs: int, n_outputs: int, hidden_size: int = 64, num_layers: int = 1, dropout: float = 0.3
    ):
        super().__init__()
        try:
            layer = _CELLS[cell]
        except KeyError:
            raise KeyError(f"未知的循环单元 {cell!r}，可选：{', '.join(CELLS)}") from None
        # 层间 Dropout 只在多层时有意义；最后一层输出另接 Dropout
        self.rnn = layer(n_inputs, hidden_size, num_layers=num_layers, batch_first=True,
                         dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, n_outputs))

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


class _SequenceModel:
    """两个预测器的共用部分：特征预处理器（含健康基线）+ 序列构造 + 一个或多个 SequenceNet。

    用 joblib 保存整个对象，网络以 CPU 上的 state_dict 保存、加载时重建，与随机森林 / GBR 的 model.joblib 一样
    可用 joblib.load 读回。
    """

    def __init__(
        self, cell: str, preprocessor: FeaturePreprocessor, n_outputs: int, seq_len: int = SEQ_LEN,
        hidden_size: int = 64, num_layers: int = 1, dropout: float = 0.3,
    ):
        if cell not in _CELLS:
            raise KeyError(f"未知的循环单元 {cell!r}，可选：{', '.join(CELLS)}")
        if seq_len < 1:
            raise ValueError(f"序列长度应为正整数，实际为 {seq_len}")
        self.model_name = cell
        self.preprocessor = preprocessor
        self.n_outputs = n_outputs
        self.seq_len = int(seq_len)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.networks: list[SequenceNet] = []
        self.info: dict = {}  # 训练信息（如最优 epoch），随模型保存
        self._device = torch.device("cpu")

    @property
    def n_inputs(self) -> int:
        return len(self.preprocessor.output_names)

    def new_network(self) -> SequenceNet:
        """按本模型的结构新建一个网络（随机初始化），放在当前设备上。"""
        network = SequenceNet(self.model_name, self.n_inputs, self.n_outputs, self.hidden_size, self.num_layers, self.dropout)
        return network.to(self._device)

    def to(self, device: str | torch.device):
        self._device = torch.device(device)
        for network in self.networks:
            network.to(self._device)
        return self

    def sequences(
        self, table: pd.DataFrame, baselines: pd.DataFrame | None = None, ends=None, max_history: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """快照特征表 → (网络输入, 每个序列的真实快照数, 终点快照的行)。

        网络输入的形状为 (终点数, seq_len, 特征数)、float32。table 先按 (bearing_id, snapshot_index) 排序；
        ends 为作为序列终点的行标签，结果按 ends 的顺序，默认为排序后的每一行。序列的构造与 max_history 见
        sequence_windows。baselines 用于补充或覆盖保存的健康基线（如在线诊断一个新轴承），见
        FeaturePreprocessor.prepare。

        Raises:
            ValueError: table 为空。
        """
        table = sort_snapshots(table)
        windows = sequence_windows(table, self.seq_len, ends, max_history)
        x = self.preprocessor.transform(table, baselines)[windows].astype(np.float32)
        return x, history_lengths(windows), table.iloc[windows[:, -1]]

    def inputs(
        self, table: pd.DataFrame, baselines: pd.DataFrame | None = None, ends=None, max_history: int | None = None
    ) -> np.ndarray:
        """快照特征表 → 网络输入，形状 (终点数, seq_len, 特征数)、float32；参数同 sequences。"""
        return self.sequences(table, baselines, ends, max_history)[0]

    @torch.no_grad()
    def _forward(self, network: SequenceNet, x: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        network.eval()
        out = [
            network(torch.from_numpy(x[i:i + batch_size]).to(self._device)).float().cpu().numpy()
            for i in range(0, len(x), batch_size)
        ]
        return np.concatenate(out) if out else np.empty((0, self.n_outputs), dtype=np.float32)

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["networks"] = [{k: v.detach().cpu() for k, v in n.state_dict().items()} for n in self.networks]
        state["_device"] = "cpu"
        return state

    def __setstate__(self, state: dict) -> None:
        weights = state.pop("networks")
        self.__dict__.update(state)
        self._device = torch.device("cpu")
        self.networks = []
        for w in weights:
            network = self.new_network()
            network.load_state_dict(w)
            self.networks.append(network)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu"):
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"{path} 不是 {cls.__name__}")
        return obj.to(device)


class SequenceFailureLocationClassifier(_SequenceModel):
    """快照特征表 → 失效部位与置信度：每个快照以它为终点的 seq_len 个连续快照的特征序列为输入。

    网络只输出训练中出现过的类别（classes），其余失效部位的概率为 0，与 FailureLocationClassifier 相同。
    """

    def __init__(
        self, cell: str, preprocessor: FeaturePreprocessor, classes: Sequence[str], seq_len: int = SEQ_LEN,
        hidden_size: int = 64, num_layers: int = 1, dropout: float = 0.3,
    ):
        unknown = sorted(set(classes) - set(FAILURE_LOCATIONS))
        if unknown:
            raise ValueError(f"未知的失效部位 {unknown}，可选：{', '.join(FAILURE_LOCATIONS)}")
        self.classes = tuple(c for c in FAILURE_LOCATIONS if c in classes)
        super().__init__(cell, preprocessor, len(self.classes), seq_len, hidden_size, num_layers, dropout)
        self.networks = [self.new_network()]

    @property
    def network(self) -> SequenceNet:
        return self.networks[0]

    def class_indices(self, labels: Sequence[str]) -> np.ndarray:
        """失效部位 → 网络输出的类别下标。"""
        return np.array([self.classes.index(label) for label in labels], dtype=np.int64)

    def predict_inputs(self, x: np.ndarray) -> np.ndarray:
        """网络输入 → 各训练类别的 softmax 概率，形状 (终点数, len(classes))。"""
        logits = self._forward(self.network, x).astype(np.float64)
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def predict(
        self, table: pd.DataFrame, baselines: pd.DataFrame | None = None, ends=None, max_history: int | None = None
    ) -> pd.DataFrame:
        """每个终点一行：failure_location、confidence、四类失效部位的概率 prob_<类别>，以及 n_history。

        终点默认为 table 的每一行，按 (bearing_id, snapshot_index) 排序，所以只传入一个轴承时最后一行就是最新
        快照的结果；传入 ends（行标签）时按 ends 的顺序。行索引为终点在 table 中的行标签。终点的序列取 table 中
        同一轴承在它之前的连续快照，不足 seq_len 个时用最早的快照补齐。n_history 为序列中真实快照的个数：
        训练中没有补齐的序列，n_history < seq_len 时准确率下降而置信度基本不变，调用方应据此提示结果不可靠。
        max_history 见 sequence_windows。
        """
        x, n_history, end_rows = self.sequences(table, baselines, ends, max_history)
        out = probability_frame(self.predict_inputs(x), self.classes, end_rows.index)
        out["n_history"] = n_history
        return out


class SequenceRulPredictor(_SequenceModel):
    """快照特征表 → 剩余寿命点估计与区间（分钟），输出的列为 RulPredictor.predict 的列加上 n_history。

    由若干个结构相同、随机种子不同的网络组成（add_network 逐个加入）：点估计为各网络归一化剩余寿命预测的平均，
    区间为它们的 quantiles 分位数。换算为分钟的方式与 RulPredictor 相同（ŷ 截断到 [0, 0.99] 后 ŷ/(1−ŷ)·Pₜ）。
    """

    def __init__(
        self, cell: str, preprocessor: FeaturePreprocessor, seq_len: int = SEQ_LEN, hidden_size: int = 64,
        num_layers: int = 1, dropout: float = 0.3, quantiles: Sequence[float] = DEFAULT_QUANTILES,
    ):
        lo, hi = quantiles
        if not 0 <= lo < hi <= 1:
            raise ValueError(f"区间分位数应满足 0 <= lo < hi <= 1，实际为 {quantiles}")
        super().__init__(cell, preprocessor, 1, seq_len, hidden_size, num_layers, dropout)
        self.quantiles = (float(lo), float(hi))

    def add_network(self) -> SequenceNet:
        """新建一个网络（按当前的 torch 随机种子初始化）并加入集成，返回它供训练。"""
        network = self.new_network()
        self.networks.append(network)
        return network

    def predict_members(self, x: np.ndarray) -> np.ndarray:
        """网络输入 → 各网络未截断的归一化剩余寿命预测，形状 (网络数, 终点数)。"""
        if not self.networks:
            raise RuntimeError("剩余寿命预测器中没有训练好的网络")
        return np.stack([self._forward(n, x)[:, 0] for n in self.networks]).astype(np.float64)

    def predict_norm(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """网络输入 → (点估计, 下界, 上界)，均为未截断的归一化剩余寿命；保证 下界 ≤ 点估计 ≤ 上界。"""
        members = self.predict_members(x)
        point = members.mean(axis=0)
        lower, upper = np.quantile(members, self.quantiles, axis=0)
        return point, np.minimum(lower, point), np.maximum(upper, point)

    def predict(
        self, table: pd.DataFrame, baselines: pd.DataFrame | None = None, ends=None, max_history: int | None = None
    ) -> pd.DataFrame:
        """每个终点一行：rul_norm_pred（截断到 [0, 0.99]）、rul_pred_min、rul_lower_min、rul_upper_min（分钟），
        以及 n_history。

        终点的 snapshot_index 作为已运行时间 Pₜ。终点、行的顺序、序列的构造与 n_history 的含义同
        SequenceFailureLocationClassifier.predict：n_history < seq_len 的序列训练中没有见过，误差更大。
        """
        if not self.networks:
            raise RuntimeError("剩余寿命预测器中没有训练好的网络")
        x, n_history, end_rows = self.sequences(table, baselines, ends, max_history)
        point, lower, upper = self.predict_norm(x)
        elapsed = end_rows["snapshot_index"].to_numpy()
        return pd.DataFrame({
            "rul_norm_pred": np.clip(point, 0.0, RUL_NORM_MAX),
            "rul_pred_min": rul_minutes(point, elapsed),
            "rul_lower_min": rul_minutes(lower, elapsed),
            "rul_upper_min": rul_minutes(upper, elapsed),
            "n_history": n_history,
        }, index=end_rows.index)
