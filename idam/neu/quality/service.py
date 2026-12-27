"""质检服务（测试切入点 S3）：从产线模拟器取下一批图片，检测、写入检测记录、按规则发出缺陷预警，不涉及大模型。

处理一批（process_next_batch / process_pieces）：
1. 先核对：件号不能已有检测记录，每个机台的件不能早于该机台已有的最新检测记录（缺陷预警按时间顺序判断，不回头重算）。
2. 按（时间戳，件号）顺序对每件调用检测器；全部检测完才写数据库，检测器出错时这一批什么都不写、产线不前进。
3. 每个框写一条检测记录（按置信度从高到低写入）；未检出缺陷时写一条缺陷类别为空的记录。
4. 每写完一件就判断以它为最新一件的连续段是否发出缺陷预警（规则见 evaluate_warning），整批在一个事务中提交。

缺陷预警的状态不保存在内存中：每件都从数据库中该机台的检测记录往回数连续段，所以服务重启、从已有数据库续跑
时规则照常生效。

依赖通过构造参数注入：检测器（Detector 接口；测试中为 tests/conftest.py 的 ScriptedDetector）、数据库位置
（文件路径或 ":memory:"）、产线模拟器（ProductionLine，含时钟：每件的时间戳由它给出）、设置（QualitySettings）与
工艺原因查询 cause_lookup(缺陷类别) -> str | None（工单 #15：idam.neu.rag.ProcessDocIndex.cause_lookup，按元数据取该缺陷类别
工艺文件的“可能的工艺原因”与“处置措施”两节的关键词；不给出时关联工艺原因摘要为空）。
查询只通过 service.queries（QualityQueries，独立的只读连接）。
"""

from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import datetime
import math
from pathlib import Path

import pandas as pd
from sqlalchemy import and_, delete, distinct, func, or_, select
from sqlalchemy.orm import Session

from idam.config import project_path
from idam.neu.detector import DetectedBox, Detector
from idam.neu.metadata import CLASS_NAMES, CLASS_ZH
from idam.neu.quality.db import Base, DefectWarning, InspectionRecord, SqliteDatabase
from idam.neu.quality.line import LineSettings, Piece, ProductionLine
from idam.neu.quality.queries import PieceResult, QualityQueries, format_time, piece_records, streak_back

DEFAULT_CONFIG = "configs/neu.toml"
DEFAULT_DB = "results/neu/quality/quality.db"
TREND_BUCKET_INTERVALS = 10   # 趋势默认每桶 10 个生产间隔（interval_s = 60 时为 10 分钟，每个机台约 10 件）

CauseLookup = Callable[[str], str | None]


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

    @property
    def trend_bucket_minutes(self) -> float:
        """machine_trend 默认每桶的分钟数：TREND_BUCKET_INTERVALS 个生产间隔。"""
        return TREND_BUCKET_INTERVALS * self.line.interval_s / 60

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
    return sorted(boxes, key=lambda b: -b.confidence)   # 稳定排序：同分保持检测器的输出顺序


def _not_after(piece: Piece):
    """检测记录中与 piece 同机台、（时间戳，件号）不晚于 piece 的条件。"""
    record = InspectionRecord
    return and_(record.machine_id == piece.machine_id,
                or_(record.timestamp < piece.timestamp,
                    and_(record.timestamp == piece.timestamp, record.piece_id <= piece.piece_id)))


def evaluate_warning(session: Session, piece: Piece, warning_streak: int,
                     cause_lookup: CauseLookup | None = None) -> tuple[str, DefectWarning] | None:
    """piece 的检测记录写入（flush）后，判断以它为最新一件的连续段是否发出缺陷预警。

    从 piece 往回数（只看该机台时间戳、件号不晚于 piece 的检测记录，与数据库中是否已有更晚的件无关）：设 piece 的
    主缺陷为 c，数出主缺陷同为 c 的连续件数 L，遇到其他主缺陷或未检出缺陷的一件即停止。然后：
    - piece 未检出缺陷，或 L < warning_streak：不处理；
    - 这段连续段还没有缺陷预警（以连续段首件的件号识别）：新建一条，触发时间为 piece 的时间戳，连续件数为 L
      （按时间顺序处理时 L = warning_streak），关联工艺原因摘要取 cause_lookup(c)；
    - 已有：只更新连续件数与末件件号，不重复发出。
    其他机台的件不影响本机台的连续段。返回 ("new" | "updated", 缺陷预警行)，不处理时返回 None。
    """
    with closing(piece_records(session, _not_after(piece), newest_first=True)) as pieces:
        streak = streak_back((records[0].piece_id, records[0].defect_class) for records in pieces)
    if streak.defect_class is None or streak.length < warning_streak:
        return None
    warning = session.scalars(
        select(DefectWarning).where(DefectWarning.machine_id == piece.machine_id,
                                    DefectWarning.defect_class == streak.defect_class,
                                    DefectWarning.first_piece_id == streak.first_piece_id)
    ).first()
    if warning is not None:
        warning.streak_length, warning.last_piece_id = streak.length, piece.piece_id
        return "updated", warning
    cause = cause_lookup(streak.defect_class) if cause_lookup is not None else None
    warning = DefectWarning(machine_id=piece.machine_id, defect_class=streak.defect_class, triggered_at=piece.timestamp,
                            streak_length=streak.length, first_piece_id=streak.first_piece_id,
                            last_piece_id=piece.piece_id, cause_summary=str(cause) if cause else None)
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
        settings: 用到其中的 warning_streak（连续几件同类主缺陷触发缺陷预警）、batch_size（process_next_batch
            默认每批的件数）与 trend_bucket_minutes（查询中趋势默认每桶的分钟数）；产线设置与数据库路径只由
            from_config 使用。
        cause_lookup: 缺陷类别（英文名）→ 关联工艺原因摘要，发出缺陷预警时调用一次。
        reset: 先清空两张表，产线回到开头。
    """

    def __init__(self, detector: Detector, db: str | Path = ":memory:", line: ProductionLine | None = None,
                 settings: QualitySettings = QualitySettings(), *, cause_lookup: CauseLookup | None = None,
                 reset: bool = False):
        self.detector = detector
        self.line = line
        self.settings = settings
        self.cause_lookup = cause_lookup
        self.database = SqliteDatabase(db)
        self._engine = self.database.writer_engine()
        try:
            Base.metadata.create_all(self._engine)
            if reset:
                self.reset()
            elif line is not None:
                self._resume()
            self.queries = QualityQueries(self.database.readonly_engine(), settings.warning_streak,
                                          settings.trend_bucket_minutes)
        except Exception:
            self._engine.dispose()
            raise

    @classmethod
    def from_config(cls, config: Mapping, detector: Detector, *, db: str | Path | None = None,
                    split: pd.DataFrame | None = None, reset: bool = False,
                    cause_lookup: CauseLookup | None = None) -> "QualityService":
        """按 configs/neu.toml 构造：设置读自 [quality]，产线见 ProductionLine.from_config（split 默认读
        <results_dir>/split.csv），db 默认为 [quality] 的 db_path。"""
        settings = QualitySettings.from_config(config.get("quality", {}))
        line = ProductionLine.from_config(config, split)
        return cls(detector, project_path(db if db is not None else settings.db_path), line, settings,
                   cause_lookup=cause_lookup, reset=reset)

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
        record = InspectionRecord
        with self._engine.connect() as conn:
            return [tuple(row) for row in conn.execute(
                select(record.piece_id, record.machine_id, record.image_id).distinct().order_by(record.piece_id))]

    def _resume(self) -> None:
        done = self._recorded_pieces()
        expected = [(p.piece_id, p.machine_id, p.image_id) for p in self.line.pieces[:len(done)]]
        if done != expected:
            raise ValueError(f"数据库 {self.database} 中已有 {len(done)} 件的检测记录，与产线模拟器的排产不一致；"
                             "请用 reset=True（命令行 --reset）清空后重跑")
        self.line.seek(len(done))

    def processed_count(self) -> int:
        with self._engine.connect() as conn:
            return conn.execute(select(func.count(distinct(InspectionRecord.piece_id)))).scalar_one()

    def progress(self) -> dict:
        """处理进度：已处理件数、产线总件数、剩余件数与下一件的时间（没有产线时后三项为 None）。"""
        line = self.line
        upcoming = line.peek(1) if line is not None and not line.done else []
        return {
            "processed": self.processed_count(),
            "total": None if line is None else line.total,
            "remaining": None if line is None else line.remaining,
            "next_time": format_time(upcoming[0].timestamp) if upcoming else None,
            "warning_streak": self.settings.warning_streak,
        }

    def reset(self) -> None:
        """清空检测记录与缺陷预警，产线回到开头。"""
        with Session(self._engine) as session, session.begin():
            session.execute(delete(DefectWarning))
            session.execute(delete(InspectionRecord))
        if self.line is not None:
            self.line.reset()

    # ---------- 处理 ----------

    def process_next_batch(self, size: int | None = None) -> BatchResult:
        """处理产线的下一批（默认 settings.batch_size 件，不足时处理剩下的；产线已结束时返回空批）。
        size 不是正整数时报 ValueError。"""
        if self.line is None:
            raise ValueError("没有产线模拟器，只能用 process_pieces")
        batch = self.line.peek(self.settings.batch_size if size is None else size)
        result = self.process_pieces(batch)
        self.line.advance(len(batch))
        return BatchResult(result.pieces, result.new_warnings, result.updated_warnings, result.processed,
                           self.line.total, self.line.remaining)

    def _check_new_pieces(self, pieces: Sequence[Piece]) -> None:
        """件号不能重复或已有检测记录；每个机台在这一批中的第一件须晚于该机台已有的最新检测记录。"""
        ids = [p.piece_id for p in pieces]
        if len(set(ids)) != len(ids):
            raise ValueError("一批中有重复的件号")
        if not pieces:
            return
        record = InspectionRecord
        first_of_machine: dict[int, Piece] = {}
        for piece in pieces:
            first_of_machine.setdefault(piece.machine_id, piece)
        with self._engine.connect() as conn:
            existing = conn.execute(select(record.piece_id).where(record.piece_id.in_(ids)).limit(1)).scalar()
            if existing is not None:
                raise ValueError(f"件号 {existing} 已有检测记录")
            for machine_id, first in first_of_machine.items():
                latest = conn.execute(
                    select(record.timestamp, record.piece_id).where(record.machine_id == machine_id)
                    .order_by(record.timestamp.desc(), record.piece_id.desc()).limit(1)
                ).first()
                if latest is not None and (first.timestamp, first.piece_id) <= (latest.timestamp, latest.piece_id):
                    raise ValueError(
                        f"{machine_id} 号机台的件号 {first.piece_id}（{format_time(first.timestamp)}）不晚于该机台已有的"
                        f"最新检测记录（件号 {latest.piece_id}，{format_time(latest.timestamp)}）；缺陷预警按时间顺序判断，"
                        "每个机台的件须按时间顺序处理")

    def process_pieces(self, pieces: Sequence[Piece]) -> BatchResult:
        """检测并写入 pieces（按时间戳、件号排序后处理），整批一个事务。件号重复或已有检测记录、某机台的件早于
        该机台已有的最新检测记录时报 ValueError，什么都不写。"""
        pieces = sorted(pieces, key=lambda p: (p.timestamp, p.piece_id))
        self._check_new_pieces(pieces)
        detections = [_check_boxes(list(self.detector.detect(p.image_path)), p.image_id) for p in pieces]

        results, created, updated = [], {}, {}
        with Session(self._engine) as session, session.begin():
            for piece, boxes in zip(pieces, detections):
                session.add_all(self._records(piece, boxes))
                session.flush()
                change = evaluate_warning(session, piece, self.settings.warning_streak, self.cause_lookup)
                if change is not None:
                    session.flush()
                    kind, warning = change
                    (created if kind == "new" else updated)[warning.id] = warning
                with closing(piece_records(session, InspectionRecord.piece_id == piece.piece_id)) as written:
                    results.append(PieceResult.from_records(next(written), piece.machine_seq))
            new = tuple(WarningInfo.of(w) for w in created.values())
            extended = tuple(WarningInfo.of(w) for key, w in updated.items() if key not in created)
            processed = session.scalar(select(func.count(distinct(InspectionRecord.piece_id))))
        line = self.line
        return BatchResult(tuple(results), new, extended, processed,
                           None if line is None else line.total, None if line is None else line.remaining)

    @staticmethod
    def _records(piece: Piece, boxes: Sequence[DetectedBox]) -> list[InspectionRecord]:
        common = {"piece_id": piece.piece_id, "machine_id": piece.machine_id, "timestamp": piece.timestamp,
                  "image_id": piece.image_id}
        if not boxes:
            return [InspectionRecord(**common, defect_class=None, confidence=None)]
        return [InspectionRecord(**common, defect_class=b.defect_class, confidence=float(b.confidence),
                                 x1=float(b.x1), y1=float(b.y1), x2=float(b.x2), y2=float(b.y2)) for b in boxes]
