"""质检服务（测试切入点 S3）：从产线模拟器取下一批图片，检测、写入检测记录、按规则发出缺陷预警，不涉及大模型。

处理一批（process_next_batch / process_pieces）：
1. 按（时间戳，件号）顺序对每件调用检测器；全部检测完才写数据库，检测器出错时这一批什么都不写、产线不前进。
2. 每个框写一条检测记录（按置信度从高到低写入）；未检出缺陷时写一条缺陷类别为空的记录。
3. 每写完一件就对它所在的机台判断缺陷预警（规则见 evaluate_warning），整批在一个事务中提交。

缺陷预警的状态不保存在内存中：每件都从数据库中该机台的检测记录往回数连续段，所以服务重启、从已有数据库续跑
时规则照常生效。

依赖通过构造参数注入：检测器（Detector，测试中为 ScriptedDetector）、数据库位置（文件路径或 ":memory:"）、
产线模拟器（ProductionLine，含时钟：每件的时间戳由它给出）与工艺原因查询 cause_lookup(缺陷类别) -> str | None
（工单 #15 接入工艺文件的 RAG 检索；不给出时关联工艺原因摘要为空）。查询只通过 service.queries（QualityQueries，
独立的只读连接）。
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
import math
from pathlib import Path

import pandas as pd
from sqlalchemy import delete, distinct, func, select
from sqlalchemy.orm import Session

from idam.config import project_path
from idam.neu.detector import DetectedBox, Detector
from idam.neu.metadata import CLASS_NAMES, CLASS_ZH
from idam.neu.quality.db import Base, DefectWarning, InspectionRecord, SqliteDatabase
from idam.neu.quality.line import LineSettings, Piece, ProductionLine, line_images
from idam.neu.quality.queries import QualityQueries, format_time

DEFAULT_CONFIG = "configs/neu.toml"
DEFAULT_DB = "results/neu/quality/quality.db"

CauseLookup = Callable[[str], str | None]
R, W = InspectionRecord, DefectWarning


@dataclass(frozen=True)
class QualitySettings:
    """configs/neu.toml 的 [quality]：产线设置、缺陷预警的连续件数、每批件数与数据库路径。"""

    line: LineSettings = field(default_factory=LineSettings)
    warning_streak: int = 3
    batch_size: int = 8
    db_path: str = DEFAULT_DB

    def __post_init__(self):
        if self.warning_streak < 1:
            raise ValueError(f"warning_streak 应为正整数，实际为 {self.warning_streak}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size 应为正整数，实际为 {self.batch_size}")

    @classmethod
    def from_config(cls, section: Mapping) -> "QualitySettings":
        default = cls()
        return cls(
            line=LineSettings.from_config(section),
            warning_streak=int(section.get("warning_streak", default.warning_streak)),
            batch_size=int(section.get("batch_size", default.batch_size)),
            db_path=str(section.get("db_path", default.db_path)),
        )


# ---------- 返回结构 ----------


@dataclass(frozen=True)
class WarningInfo:
    """一条缺陷预警（defect_warnings 的一行）。"""

    warning_id: int
    machine_id: int
    defect_class: str
    triggered_at: datetime
    streak_length: int
    first_piece_id: int
    last_piece_id: int
    cause_summary: str | None

    @classmethod
    def of(cls, row: DefectWarning) -> "WarningInfo":
        return cls(row.id, row.machine_id, row.defect_class, row.triggered_at, row.streak_length,
                   row.first_piece_id, row.last_piece_id, row.cause_summary)

    def to_dict(self) -> dict:
        out = asdict(self)
        out["triggered_at"] = format_time(self.triggered_at)
        out["defect_class_zh"] = CLASS_ZH[self.defect_class]
        return out


@dataclass(frozen=True)
class PieceResult:
    """一件的检测结果：主缺陷（置信度最高的框，同分取检测器输出中靠前的）与检出框数。"""

    piece_id: int
    machine_id: int
    machine_seq: int
    timestamp: datetime
    image_id: str
    n_boxes: int
    main_defect: str | None
    main_confidence: float | None
    defect_classes: tuple[str, ...]   # 检出的缺陷类别（去重，按类别 ID）

    def to_dict(self) -> dict:
        out = asdict(self)
        out["timestamp"] = format_time(self.timestamp)
        out["main_defect_zh"] = CLASS_ZH.get(self.main_defect)
        out["main_confidence"] = None if self.main_confidence is None else round(self.main_confidence, 4)
        out["defect_classes"] = list(self.defect_classes)
        return out


@dataclass(frozen=True)
class BatchResult:
    """处理一批的结果。updated_warnings 为本批中延长了连续段的已有缺陷预警（本批新发出的只在 new_warnings 中）。"""

    pieces: tuple[PieceResult, ...]
    new_warnings: tuple[WarningInfo, ...]
    updated_warnings: tuple[WarningInfo, ...]
    processed: int              # 数据库中已处理的件数
    total: int | None           # 产线总件数（没有产线模拟器时为 None）
    remaining: int | None

    @property
    def done(self) -> bool:
        return self.remaining == 0

    def to_dict(self) -> dict:
        return {
            "n_pieces": len(self.pieces),
            "pieces": [p.to_dict() for p in self.pieces],
            "new_warnings": [w.to_dict() for w in self.new_warnings],
            "updated_warnings": [w.to_dict() for w in self.updated_warnings],
            "processed": self.processed, "total": self.total, "remaining": self.remaining,
        }


# ---------- 规则 ----------


def _check_boxes(boxes: Sequence[DetectedBox], image_id: str) -> list[DetectedBox]:
    for box in boxes:
        if box.defect_class not in CLASS_NAMES:
            raise ValueError(f"{image_id} 的检出框缺陷类别 {box.defect_class!r} 不是 NEU 缺陷类别")
        if not (math.isfinite(box.confidence) and 0.0 <= box.confidence <= 1.0):
            raise ValueError(f"{image_id} 的检出框置信度 {box.confidence!r} 不在 [0, 1] 内")
    return sorted(boxes, key=lambda b: -b.confidence)


def evaluate_warning(session: Session, piece: Piece, defect_class: str | None, warning_streak: int,
                     cause_lookup: CauseLookup | None = None) -> tuple[str, DefectWarning] | None:
    """piece 的检测记录写入（flush）后，判断它所在机台的缺陷预警。

    从该机台最新的一件往回数主缺陷与 defect_class 相同的连续件数 L（遇到其他主缺陷或未检出缺陷的一件即停止）：
    - defect_class 为 None（未检出缺陷）或 L < warning_streak：不处理；
    - 这段连续段还没有缺陷预警（以连续段首件的件号识别）：新建一条，触发时间为当前件的时间戳，连续件数为 L
      （正常情况下 L = warning_streak），关联工艺原因摘要取 cause_lookup(defect_class)；
    - 已有：只更新连续件数与末件件号，不重复发出。
    其他机台的件不影响本机台的连续段。返回 ("new" | "updated", 预警行)，不处理时返回 None。
    """
    if defect_class is None:
        return None
    rows = session.execute(
        select(R.piece_id, R.defect_class).where(R.machine_id == piece.machine_id)
        .order_by(R.timestamp.desc(), R.piece_id.desc(), R.confidence.desc(), R.id)
    )
    length, first_piece, previous = 0, None, None
    for row in rows:
        if row.piece_id == previous:   # 同一件的其余框，不是主缺陷
            continue
        previous = row.piece_id
        if row.defect_class != defect_class:
            break
        length, first_piece = length + 1, row.piece_id
    rows.close()
    if length < warning_streak:
        return None
    warning = session.scalars(
        select(W).where(W.machine_id == piece.machine_id, W.defect_class == defect_class,
                        W.first_piece_id == first_piece)
    ).first()
    if warning is not None:
        warning.streak_length, warning.last_piece_id = length, piece.piece_id
        return "updated", warning
    cause = cause_lookup(defect_class) if cause_lookup is not None else None
    warning = W(machine_id=piece.machine_id, defect_class=defect_class, triggered_at=piece.timestamp,
                streak_length=length, first_piece_id=first_piece, last_piece_id=piece.piece_id,
                cause_summary=str(cause) if cause else None)
    session.add(warning)
    return "new", warning


# ---------- 服务 ----------


class QualityService:
    """质检服务。

    Args:
        detector: 检测器（Detector 接口），收到的是 Piece.image_path。
        db: SQLite 文件路径，或 ":memory:"（测试用的共享缓存内存库）。表不存在时创建。
        line: 产线模拟器；只用 process_pieces 时可以不给。给出且数据库中已有检测记录时从已处理的件之后续跑，
            已有记录与排产的前几件不一致时报 ValueError（用 reset=True 清空）。
        warning_streak: 连续几件同类主缺陷触发缺陷预警，默认 3。
        cause_lookup: 缺陷类别（英文名）→ 关联工艺原因摘要，发出缺陷预警时调用一次。
        reset: 先清空两张表，产线回到开头。
        batch_size: process_next_batch 默认每批的件数。
    """

    def __init__(self, detector: Detector, db: str | Path = ":memory:", line: ProductionLine | None = None, *,
                 warning_streak: int = 3, cause_lookup: CauseLookup | None = None, reset: bool = False,
                 batch_size: int = 8):
        if warning_streak < 1:
            raise ValueError(f"warning_streak 应为正整数，实际为 {warning_streak}")
        if batch_size < 1:
            raise ValueError(f"batch_size 应为正整数，实际为 {batch_size}")
        self.detector = detector
        self.line = line
        self.warning_streak = warning_streak
        self.cause_lookup = cause_lookup
        self.batch_size = batch_size
        self.database = SqliteDatabase(db)
        self._engine = self.database.writer_engine()
        try:
            Base.metadata.create_all(self._engine)
            if reset:
                self.reset()
            elif line is not None:
                self._resume()
            self.queries = QualityQueries(self.database.readonly_engine(), warning_streak)
        except Exception:
            self._engine.dispose()
            raise

    @classmethod
    def from_config(cls, config: Mapping, detector: Detector, *, db: str | Path | None = None,
                    split: pd.DataFrame | None = None, reset: bool = False,
                    cause_lookup: CauseLookup | None = None) -> "QualityService":
        """按 configs/neu.toml 构造：产线用共用划分表（默认 <results_dir>/split.csv）的测试集图片，
        设置读自 [quality]；db 默认为 [quality] 的 db_path。"""
        settings = QualitySettings.from_config(config.get("quality", {}))
        if split is None:
            from idam.neu.export_split import read_split

            path = project_path(config["results_dir"]) / "split.csv"
            if not path.is_file():
                raise FileNotFoundError(f"找不到共用划分表 {path}，请先运行 python -m idam.neu.export_split")
            split = read_split(path)
        line = ProductionLine.from_images(line_images(split), settings.line)
        return cls(detector, project_path(db if db is not None else settings.db_path), line,
                   warning_streak=settings.warning_streak, cause_lookup=cause_lookup, reset=reset,
                   batch_size=settings.batch_size)

    def close(self) -> None:
        """关闭两个引擎（内存库随之释放）。"""
        self.queries.close()
        self._engine.dispose()

    def __enter__(self) -> "QualityService":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---------- 状态 ----------

    def _recorded_pieces(self) -> list[tuple[int, int, str]]:
        with self._engine.connect() as conn:
            return [tuple(row) for row in conn.execute(
                select(R.piece_id, R.machine_id, R.image_id).distinct().order_by(R.piece_id))]

    def _resume(self) -> None:
        done = self._recorded_pieces()
        expected = [(p.piece_id, p.machine_id, p.image_id) for p in self.line.pieces[:len(done)]]
        if done != expected:
            raise ValueError(f"数据库 {self.database} 中已有 {len(done)} 件的检测记录，与产线模拟器的排产不一致；"
                             "请用 reset=True（命令行 --reset）清空后重跑")
        self.line.seek(len(done))

    def processed_count(self) -> int:
        with self._engine.connect() as conn:
            return conn.execute(select(func.count(distinct(R.piece_id)))).scalar_one()

    def progress(self) -> dict:
        """处理进度：已处理件数、产线总件数、剩余件数与下一件的时间（没有产线时后三项为 None）。"""
        line = self.line
        upcoming = line.peek(1) if line is not None and not line.done else []
        return {
            "processed": self.processed_count(),
            "total": None if line is None else line.total,
            "remaining": None if line is None else line.remaining,
            "next_time": format_time(upcoming[0].timestamp) if upcoming else None,
            "warning_streak": self.warning_streak,
        }

    def reset(self) -> None:
        """清空检测记录与缺陷预警，产线回到开头。"""
        with Session(self._engine) as session, session.begin():
            session.execute(delete(W))
            session.execute(delete(R))
        if self.line is not None:
            self.line.reset()

    # ---------- 处理 ----------

    def process_next_batch(self, size: int | None = None) -> BatchResult:
        """处理产线的下一批（默认 batch_size 件，不足时处理剩下的；产线已结束时返回空批）。"""
        if self.line is None:
            raise ValueError("没有产线模拟器，只能用 process_pieces")
        batch = self.line.peek(size or self.batch_size)
        result = self.process_pieces(batch)
        self.line.advance(len(batch))
        return BatchResult(result.pieces, result.new_warnings, result.updated_warnings, result.processed,
                           self.line.total, self.line.remaining)

    def process_pieces(self, pieces: Sequence[Piece]) -> BatchResult:
        """检测并写入 pieces（按时间戳、件号排序后处理），整批一个事务。件号重复或已有检测记录时报 ValueError。"""
        pieces = sorted(pieces, key=lambda p: (p.timestamp, p.piece_id))
        ids = [p.piece_id for p in pieces]
        if len(set(ids)) != len(ids):
            raise ValueError("一批中有重复的件号")
        detections = [_check_boxes(list(self.detector.detect(p.image_path)), p.image_id) for p in pieces]

        results, created, updated = [], {}, {}
        with Session(self._engine) as session, session.begin():
            if ids:
                existing = session.scalars(select(R.piece_id).where(R.piece_id.in_(ids)).limit(1)).first()
                if existing is not None:
                    raise ValueError(f"件号 {existing} 已有检测记录")
            for piece, boxes in zip(pieces, detections):
                session.add_all(self._records(piece, boxes))
                session.flush()
                main = boxes[0] if boxes else None
                change = evaluate_warning(session, piece, main and main.defect_class, self.warning_streak,
                                          self.cause_lookup)
                if change is not None:
                    session.flush()
                    kind, warning = change
                    (created if kind == "new" else updated)[warning.id] = warning
                results.append(PieceResult(
                    piece.piece_id, piece.machine_id, piece.machine_seq, piece.timestamp, piece.image_id,
                    len(boxes), main and main.defect_class, main and main.confidence,
                    tuple(c for c in CLASS_NAMES if any(b.defect_class == c for b in boxes)),
                ))
            new = tuple(WarningInfo.of(w) for w in created.values())
            extended = tuple(WarningInfo.of(w) for key, w in updated.items() if key not in created)
            processed = session.scalar(select(func.count(distinct(R.piece_id))))
        line = self.line
        return BatchResult(tuple(results), new, extended, processed,
                           None if line is None else line.total, None if line is None else line.remaining)

    @staticmethod
    def _records(piece: Piece, boxes: Sequence[DetectedBox]) -> list[InspectionRecord]:
        common = {"piece_id": piece.piece_id, "machine_id": piece.machine_id, "timestamp": piece.timestamp,
                  "image_id": piece.image_id}
        if not boxes:
            return [R(**common, defect_class=None, confidence=None)]
        return [R(**common, defect_class=b.defect_class, confidence=float(b.confidence),
                  x1=float(b.x1), y1=float(b.y1), x2=float(b.x2), y2=float(b.y2)) for b in boxes]
