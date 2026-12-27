"""产线模拟器：把测试集图片排给 n_machines 个机台，按时间顺序逐批“生产”。

排产（schedule，固定随机种子可复现）：
1. 图片按图片编号排序（结果与输入的行顺序无关），共 N 张，机台 M 个，生产轮数 R = ⌈N / M⌉。
2. 时位 i = 0 … N−1 按时间顺序排列：第 i 个时位属于第 i // M 轮、i % M + 1 号机台。同一轮中各机台同时生产，
   时间戳为 start_time + 轮次 × interval_s；最后一轮可能不满（N = 270、M = 4 时第 68 轮只有 1、2 号机台）。
3. 注入（DefectInjection，默认 3 号机台后半段的划痕）：后半段为轮次 ≥ ⌈R × start_fraction⌉ 的各轮。在注入机台后半段的
   T 个时位中随机选 k = round(share × T) 个，放入从该缺陷类别的图片中随机抽取的 k 张；其余 N − k 张图片
   （含该类别剩下的图片）随机打乱后依次填入其余全部时位。每张图片恰好用一次。该类别的图片少于 k 张时报 ValueError。
   于是注入机台后半段该类别的占比约为 share + (1 − share) × 其余图片中该类别的占比，其他时位的占比低于原始比例。

模拟器只决定哪张图片在什么时间进入哪个机台；检出什么由检测器决定，可能与图片所属的缺陷类别不同。
Piece.true_class（图片文件名所属的缺陷类别）只用于评估，不写入数据库、不进入质检服务的输出。
"""

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
import math
from pathlib import Path

import numpy as np
import pandas as pd

from idam.config import project_path
from idam.neu.metadata import CLASS_NAMES

DEFAULT_START = datetime(2026, 12, 28, 8, 0, 0)
DEFAULT_INJECTED_CLASS = "scratches"   # 默认注入的缺陷类别（划痕）
IMAGE_COLUMNS = ("image_id", "defect_class", "det_image")


@dataclass(frozen=True)
class Piece:
    """模拟产线上的一件：一张钢材表面图片在某个时间进入某个机台。"""

    piece_id: int            # 全线件号，按时间顺序从 1 起（同一轮内按机台编号）
    machine_id: int          # 机台编号，从 1 起
    machine_seq: int         # 该机台的第几件，从 1 起（等于轮次 + 1）
    timestamp: datetime
    image_id: str            # 图片编号，如 scratches_12
    image_path: Path         # NEU-DET 图片路径
    true_class: str | None = None  # 图片所属的缺陷类别，只用于评估

    def to_dict(self) -> dict:
        out = asdict(self)
        out["timestamp"] = self.timestamp.isoformat(sep=" ", timespec="seconds")
        out["image_path"] = Path(self.image_path).as_posix()
        return out


def _round_half_up(x: float) -> int:
    return math.floor(x + 0.5)


@dataclass(frozen=True)
class DefectInjection:
    """在 machine_id 号机台的后半段（轮次 ≥ ⌈R × start_fraction⌉）集中放入 defect_class 的图片，见模块说明。"""

    machine_id: int = 3
    defect_class: str = DEFAULT_INJECTED_CLASS
    start_fraction: float = 0.5
    share: float = 0.6        # 后半段时位中预先放入该类别图片的比例

    def __post_init__(self):
        if self.defect_class not in CLASS_NAMES:
            raise ValueError(f"注入的缺陷类别 {self.defect_class!r} 应为 {CLASS_NAMES} 之一")
        if not 0.0 <= self.start_fraction < 1.0:
            raise ValueError(f"start_fraction 应在 [0, 1) 内，实际为 {self.start_fraction}")
        if not 0.0 <= self.share <= 1.0:
            raise ValueError(f"share 应在 [0, 1] 内，实际为 {self.share}")
        if self.machine_id < 1:
            raise ValueError(f"注入的机台编号应从 1 起，实际为 {self.machine_id}")


@dataclass(frozen=True)
class LineSettings:
    """产线设置，对应 configs/neu.toml 的 [quality] 中 n_machines、seed、start_time、interval_s 与 [quality.injection]。"""

    n_machines: int = 4
    seed: int = 42
    start_time: datetime = DEFAULT_START
    interval_s: float = 60.0
    injection: DefectInjection | None = field(default_factory=DefectInjection)

    def __post_init__(self):
        if self.n_machines < 1:
            raise ValueError(f"n_machines 应为正整数，实际为 {self.n_machines}")
        if self.interval_s <= 0:
            raise ValueError(f"interval_s 应为正数，实际为 {self.interval_s}")
        if self.injection is not None and self.injection.machine_id > self.n_machines:
            raise ValueError(f"注入的机台 {self.injection.machine_id} 超出机台数 {self.n_machines}")

    @property
    def half_fraction(self) -> float:
        """前、后半段的分界（占总轮数的比例）：有注入时取 start_fraction，否则 0.5。"""
        return self.injection.start_fraction if self.injection is not None else 0.5

    @classmethod
    def from_config(cls, section: Mapping) -> "LineSettings":
        """section 为配置文件的 [quality]；没有 [quality.injection] 时不注入，未给出的项取默认值。"""
        default = cls()
        start = section.get("start_time", default.start_time)
        if isinstance(start, str):
            start = datetime.fromisoformat(start)
        injection = section.get("injection")
        return cls(
            n_machines=int(section.get("n_machines", default.n_machines)),
            seed=int(section.get("seed", default.seed)),
            start_time=start,
            interval_s=float(section.get("interval_s", default.interval_s)),
            injection=None if injection is None else DefectInjection(**injection),
        )

    def to_dict(self) -> dict:
        out = asdict(self)
        out["start_time"] = self.start_time.isoformat(sep=" ", timespec="seconds")
        return out


def n_rounds(n_images: int, n_machines: int) -> int:
    return math.ceil(n_images / n_machines)


def second_half_from(n_images: int, settings: LineSettings) -> int:
    """后半段的第一件在各机台上的件序号 machine_seq：轮次 ≥ ⌈R × half_fraction⌉ 为后半段。"""
    return math.ceil(n_rounds(n_images, settings.n_machines) * settings.half_fraction) + 1


def line_images(split: pd.DataFrame, subset: str = "test") -> pd.DataFrame:
    """共用划分表（results/neu/split.csv）→ subset 子集的图片表，列为 image_id、defect_class、det_image。"""
    images = split.loc[split["subset"] == subset, list(IMAGE_COLUMNS)].reset_index(drop=True)
    if images.empty:
        raise ValueError(f"划分表中没有 {subset} 子集的图片")
    return images


def schedule(images: pd.DataFrame, settings: LineSettings = LineSettings()) -> list[Piece]:
    """排产，规则见模块说明。images 需含 image_id、defect_class、det_image 列，image_id 不能重复。"""
    missing = [c for c in IMAGE_COLUMNS if c not in images]
    if missing:
        raise ValueError(f"图片表缺少列 {missing}")
    if images["image_id"].duplicated().any():
        raise ValueError("图片表中有重复的 image_id")
    images = images.sort_values("image_id").reset_index(drop=True)
    n, m = len(images), settings.n_machines
    if n == 0:
        raise ValueError("图片表为空")
    rng = np.random.default_rng(settings.seed)
    slot_image = np.full(n, -1)
    free_slots, free_images = np.arange(n), np.arange(n)

    injection = settings.injection
    if injection is not None:
        start_round = math.ceil(n_rounds(n, m) * injection.start_fraction)
        targets = np.array([i for i in range(n) if i % m + 1 == injection.machine_id and i // m >= start_round])
        k = _round_half_up(injection.share * len(targets))
        candidates = np.flatnonzero(images["defect_class"].to_numpy() == injection.defect_class)
        if k > len(candidates):
            raise ValueError(
                f"{injection.machine_id} 号机台后半段的 {len(targets)} 个时位按 share = {injection.share} 需要 {k} 张 "
                f"{injection.defect_class} 图片，图片表中只有 {len(candidates)} 张")
        if k:
            chosen_slots = rng.choice(targets, size=k, replace=False)
            slot_image[chosen_slots] = rng.choice(candidates, size=k, replace=False)
            free_slots = np.setdiff1d(free_slots, chosen_slots)
            free_images = np.setdiff1d(free_images, slot_image[chosen_slots])
    slot_image[free_slots] = rng.permutation(free_images)

    interval = timedelta(seconds=settings.interval_s)
    pieces = []
    for i, row_index in enumerate(slot_image):
        row = images.iloc[int(row_index)]
        pieces.append(Piece(
            piece_id=i + 1, machine_id=i % m + 1, machine_seq=i // m + 1,
            timestamp=settings.start_time + (i // m) * interval,
            image_id=str(row["image_id"]), image_path=Path(row["det_image"]), true_class=str(row["defect_class"]),
        ))
    return pieces


class ProductionLine:
    """按排产顺序逐批送出 Piece 的产线模拟器（质检服务的“处理下一批图片”）。

    position 为已送出的件数；next_batch(n) 送出接下来的 n 件（不足 n 件时送出剩下的）并前移，
    peek(n) 只看不前移，seek(k) 跳到第 k 件之后（质检服务从已有数据库续跑时用），reset() 回到开头。
    """

    def __init__(self, pieces: Sequence[Piece], settings: LineSettings | None = None):
        self.pieces: tuple[Piece, ...] = tuple(pieces)
        if [p.piece_id for p in self.pieces] != list(range(1, len(self.pieces) + 1)):
            raise ValueError("pieces 的件号应按顺序为 1 … N")
        self.settings = settings
        self.position = 0

    @classmethod
    def from_images(cls, images: pd.DataFrame, settings: LineSettings = LineSettings()) -> "ProductionLine":
        return cls(schedule(images, settings), settings)

    @classmethod
    def from_config(cls, config: Mapping, split: pd.DataFrame | None = None) -> "ProductionLine":
        """按配置排产（固定种子，每次相同）：图片为共用划分表的测试集，split 默认读 <results_dir>/split.csv，
        产线设置读自 [quality]。划分表不存在时报 FileNotFoundError。"""
        if split is None:
            from idam.neu.export_split import read_split

            path = project_path(config["results_dir"]) / "split.csv"
            if not path.is_file():
                raise FileNotFoundError(f"找不到共用划分表 {path}，请先运行 python -m idam.neu.export_split")
            split = read_split(path)
        return cls.from_images(line_images(split), LineSettings.from_config(config.get("quality", {})))

    @property
    def total(self) -> int:
        return len(self.pieces)

    @property
    def remaining(self) -> int:
        return self.total - self.position

    @property
    def done(self) -> bool:
        return self.position >= self.total

    @property
    def n_machines(self) -> int:
        return max((p.machine_id for p in self.pieces), default=0)

    @property
    def second_half_from(self) -> int:
        """后半段第一件的机台件序号（见 second_half_from）；没有 settings 时按 0.5 分界。"""
        settings = self.settings or LineSettings(n_machines=max(self.n_machines, 1), injection=None)
        return second_half_from(self.total, settings)

    def peek(self, n: int) -> list[Piece]:
        if n < 1:
            raise ValueError(f"每批件数应为正整数，实际为 {n}")
        return list(self.pieces[self.position:self.position + n])

    def advance(self, n: int) -> None:
        self.seek(self.position + n)

    def next_batch(self, n: int) -> list[Piece]:
        batch = self.peek(n)
        self.advance(len(batch))
        return batch

    def seek(self, position: int) -> None:
        if not 0 <= position <= self.total:
            raise ValueError(f"位置应在 0 ~ {self.total} 之间，实际为 {position}")
        self.position = position

    def reset(self) -> None:
        self.position = 0

    def schedule_table(self) -> pd.DataFrame:
        """排产表，每件一行（Piece 的全部字段，另加 half：first / second）。"""
        table = pd.DataFrame([p.to_dict() for p in self.pieces])
        table["timestamp"] = pd.to_datetime(table["timestamp"])
        table["half"] = np.where(table["machine_seq"] >= self.second_half_from, "second", "first")
        return table
