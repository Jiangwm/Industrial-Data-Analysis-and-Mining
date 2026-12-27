"""质检数据库的只读查询（质检智能体的查询工具，工单 #15 包装成 LangChain 工具），以及“主缺陷”与连续段的共用实现。

QualityQueries 的公开成员只有下面的查询方法与 from_path、close；只读引擎保存在私有属性中。每个方法只执行预先写好的
SELECT，参数经过校验后作为绑定参数传入，不接受 SQL 文本。

查询工具（QUERY_TOOLS，返回可直接写成 JSON 的 dict，时间为 "YYYY-MM-DD HH:MM:SS" 字符串）：
    defect_counts(machine_id, start, end)                    按缺陷类别统计检出框数与件数
    machine_trend(machine_id, bucket_minutes, last_buckets)  某机台近期按时间分桶的主缺陷构成
    recent_warnings(limit, machine_id)                       最近的缺陷预警
    list_records(machine_id, defect_class, start, end, limit)   按条件列出检测记录（新的在前）
    machine_summary()                                        各机台的件数、主缺陷构成、缺陷预警数与当前连续段（看板用）
pieces(machine_id) 返回每件的主缺陷，不限条数，供命令行汇总与看板使用，不作为大模型工具。

只读的保证（连接的三层限制见 idam.neu.quality.db）：
- 文件库：只读引擎以 SQLite URI 的 mode=ro 打开，并设置 PRAGMA query_only = ON 与只允许读的授权回调；
- 内存库（只在测试中使用）：没有 mode=ro，只靠 query_only 与授权回调；
- QualityQueries 构造时检查 query_only 已打开，不公开引擎，智能体的工具只能调用上面固定的查询方法。
  这一层针对的是工具接口：同一进程中的 Python 代码若取到私有引擎的底层 sqlite3 连接，可以撤掉授权回调
  （set_authorizer(None)）并关掉 query_only，内存库因此可被改写，文件库仍有 mode=ro。

约定：
- 一件的主缺陷为置信度最高的框（同分取先写入的，即检测器输出中靠前的框）；未检出缺陷的件主缺陷为 None。
  这条规则只在 piece_records 中实现，缺陷预警（service.evaluate_warning）、趋势、看板与汇总都用它。
- machine_id 必须是数据库中已有检测记录的机台，否则报 ValueError，并说明已有哪些机台。
- 时间范围为左闭右开 [start, end)，start、end 可省略，接受 datetime 或 ISO 8601 字符串（如 "2026-12-28 08:30"）。
- 缺陷类别参数接受英文名（scratches）或中文名（划痕）；list_records 的 defect_class = "none"（NO_DEFECT）表示
  未检出缺陷的记录。
- 输出中置信度保留 4 位小数、坐标 1 位、占比 4 位。
"""

from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from itertools import groupby
import math
from operator import attrgetter
from pathlib import Path

from sqlalchemy import Engine, Row, distinct, func, select

from idam.neu.metadata import CLASS_NAMES, CLASS_ZH
from idam.neu.quality.db import DefectWarning, InspectionRecord, SqliteDatabase, is_query_only

QUERY_TOOLS = ("defect_counts", "machine_trend", "recent_warnings", "list_records", "machine_summary")
NO_DEFECT = "none"
MAX_LIST_LIMIT = 1000      # 只为防止误传过大的 limit；交给大模型的工具（工单 #15）另行限制条数
MAX_WARNING_LIMIT = 1000
MAX_TREND_BUCKETS = 1000
DEFAULT_BUCKET_MINUTES = 10.0          # 质检服务按 [quality] 设为 10 个生产间隔（QualitySettings.trend_bucket_minutes）
MAX_BUCKET_MINUTES = 7 * 24 * 60
CONFIDENCE_DECIMALS, COORD_DECIMALS, SHARE_DECIMALS = 4, 1, 4
_ZH_TO_NAME = {zh: name for name, zh in CLASS_ZH.items()}


# ---------- 参数 ----------


def parse_time(value: datetime | str | None) -> datetime | None:
    """datetime 或 ISO 8601 字符串 → 不带时区的 datetime；None 原样返回。

    检测记录的时间戳是不带时区的模拟时间，带时区的输入（如 "…+08:00"、"…Z"）去掉时区后按同一时刻的钟面时间比较。
    """
    if value is None:
        return None
    if not isinstance(value, datetime):
        try:
            value = datetime.fromisoformat(str(value).strip())
        except ValueError:
            raise ValueError(f"时间 {value!r} 的格式应为 ISO 8601，如 2026-12-28 08:30:00") from None
    return value.replace(tzinfo=None)


def format_time(value: datetime | None) -> str | None:
    return None if value is None else value.isoformat(sep=" ", timespec="seconds")


def resolve_defect_class(value: str, allow_none: bool = False) -> str:
    """缺陷类别的英文名或中文名 → 英文名；allow_none 时 "none" 表示未检出缺陷（返回 NO_DEFECT）。"""
    text = str(value).strip()
    if text in CLASS_NAMES:
        return text
    if text in _ZH_TO_NAME:
        return _ZH_TO_NAME[text]
    if allow_none and text.lower() == NO_DEFECT:
        return NO_DEFECT
    options = "、".join(f"{name}（{CLASS_ZH[name]}）" for name in CLASS_NAMES) + ("，或 none（未检出缺陷）" if allow_none else "")
    raise ValueError(f"未知的缺陷类别 {value!r}，可选：{options}")


def _machine(machine_id, required: bool = False) -> int | None:
    if machine_id is None:
        if required:
            raise ValueError("需要给出机台编号 machine_id")
        return None
    try:
        value = int(machine_id)
        valid = not isinstance(machine_id, bool) and value == float(machine_id) and value >= 1
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError(f"机台编号应为正整数，实际为 {machine_id!r}")
    return value


def _bounded(value, name: str, lo: int, hi: int) -> int:
    try:
        number = int(value)
        valid = not isinstance(value, bool) and number == float(value) and lo <= number <= hi
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError(f"{name} 应为 {lo} ~ {hi} 之间的整数，实际为 {value!r}")
    return number


def _bucket_width(minutes) -> timedelta:
    """桶的时长（分钟，可为小数）→ 取整到秒的 timedelta，须在 1 秒 ~ MAX_BUCKET_MINUTES 分钟之间。"""
    try:
        number = float(minutes)
        valid = not isinstance(minutes, bool) and math.isfinite(number) and round(number * 60) >= 1 \
            and number <= MAX_BUCKET_MINUTES
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError(f"bucket_minutes 应为 1 秒（1/60 分钟）~ {MAX_BUCKET_MINUTES} 分钟之间的分钟数，实际为 {minutes!r}")
    return timedelta(seconds=round(number * 60))


def _time_range(start, end) -> tuple[datetime | None, datetime | None]:
    start, end = parse_time(start), parse_time(end)
    if start is not None and end is not None and start >= end:
        raise ValueError(f"开始时间 {format_time(start)} 应早于结束时间 {format_time(end)}")
    return start, end


def _record_conditions(machine_id: int | None, start: datetime | None, end: datetime | None) -> list:
    conditions = []
    if machine_id is not None:
        conditions.append(InspectionRecord.machine_id == machine_id)
    if start is not None:
        conditions.append(InspectionRecord.timestamp >= start)
    if end is not None:
        conditions.append(InspectionRecord.timestamp < end)
    return conditions


def _require_machine(conn, machine_id: int | None) -> None:
    """machine_id 不为 None 时，确认数据库中有该机台的检测记录，否则报 ValueError 并列出已有检测记录的机台。"""
    if machine_id is None:
        return
    found = conn.execute(
        select(InspectionRecord.id).where(InspectionRecord.machine_id == machine_id).limit(1)
    ).first()
    if found is None:
        known = conn.execute(
            select(InspectionRecord.machine_id).distinct().order_by(InspectionRecord.machine_id)
        ).scalars().all()
        where = f"已有检测记录的机台为 {'、'.join(map(str, known))}" if known else "数据库中还没有检测记录"
        raise ValueError(f"没有 {machine_id} 号机台的检测记录（{where}）")


def _round(value: float | None, decimals: int) -> float | None:
    return None if value is None else round(float(value), decimals)


# ---------- 件、主缺陷与连续段 ----------


@dataclass(frozen=True)
class PieceResult:
    """一件的检测结果：主缺陷（置信度最高的框，同分取检测器输出中靠前的）与检出框数。"""

    piece_id: int
    machine_id: int
    machine_seq: int                  # 该机台的第几件，从 1 起
    timestamp: datetime
    image_id: str
    n_boxes: int
    main_defect: str | None           # 未检出缺陷时为 None
    main_confidence: float | None
    defect_classes: tuple[str, ...]   # 检出的缺陷类别（去重，按类别 ID）

    @classmethod
    def from_records(cls, records: Sequence[Row], machine_seq: int) -> "PieceResult":
        """piece_records 给出的一件的检测记录（第一条为主缺陷）→ PieceResult。"""
        main = records[0]
        found = {r.defect_class for r in records} - {None}
        return cls(main.piece_id, main.machine_id, machine_seq, main.timestamp, main.image_id,
                   sum(r.defect_class is not None for r in records), main.defect_class, main.confidence,
                   tuple(name for name in CLASS_NAMES if name in found))

    def to_dict(self) -> dict:
        out = asdict(self)
        out["timestamp"] = format_time(self.timestamp)
        out["main_defect_zh"] = CLASS_ZH.get(self.main_defect)
        out["main_confidence"] = _round(self.main_confidence, CONFIDENCE_DECIMALS)
        out["defect_classes"] = list(self.defect_classes)
        return out


def piece_records(conn, *conditions, newest_first: bool = False) -> Iterator[list[Row]]:
    """符合条件的检测记录按件归并，每件一个记录列表，第一条即该件的主缺陷：同一件内按置信度从高到低、同分按写入顺序
    （记录 id）排列；未检出缺陷的件只有一条 defect_class 为 None 的记录。

    件按机台、（时间戳，件号）排序，newest_first 时同一机台内从新到旧。conn 为 Connection 或 Session；
    提前停止迭代时用 contextlib.closing 关闭游标。
    """
    record = InspectionRecord
    order = (record.timestamp.desc(), record.piece_id.desc()) if newest_first else (record.timestamp, record.piece_id)
    result = conn.execute(
        select(record.piece_id, record.machine_id, record.timestamp, record.image_id, record.defect_class,
               record.confidence)
        .where(*conditions).order_by(record.machine_id, *order, record.confidence.desc(), record.id)
    )
    try:
        for _, records in groupby(result, key=attrgetter("piece_id")):
            yield list(records)
    finally:
        result.close()


@dataclass(frozen=True)
class Streak:
    """以某一件为最新一件的连续段：该件的主缺陷、往回数主缺陷相同的连续件数与连续段首件的件号。
    该件未检出缺陷时 defect_class 为 None、length 为 0。"""

    defect_class: str | None = None
    length: int = 0
    first_piece_id: int | None = None

    def to_dict(self) -> dict:
        return {"defect_class": self.defect_class, "defect_class_zh": CLASS_ZH.get(self.defect_class),
                "length": self.length}


def streak_back(main_defects: Iterable[tuple[int, str | None]]) -> Streak:
    """同一机台各件的（件号，主缺陷），从新到旧 → 第一件（最新一件）所在的连续段。
    遇到主缺陷不同或未检出缺陷的一件即停止，不再读取后面的件。"""
    pieces = iter(main_defects)
    newest = next(pieces, None)
    if newest is None or newest[1] is None:
        return Streak()
    main, length, first = newest[1], 1, newest[0]
    for piece_id, defect in pieces:
        if defect != main:
            break
        length, first = length + 1, piece_id
    return Streak(main, length, first)


def _load_pieces(conn, machine_id: int | None = None) -> list[PieceResult]:
    """每件一个 PieceResult（按机台、时间顺序），machine_seq 为该机台的第几件。"""
    conditions = [] if machine_id is None else [InspectionRecord.machine_id == machine_id]
    seq: dict[int, int] = defaultdict(int)
    pieces = []
    for records in piece_records(conn, *conditions):
        seq[records[0].machine_id] += 1
        pieces.append(PieceResult.from_records(records, seq[records[0].machine_id]))
    return pieces


def _current_streak(pieces: Sequence[PieceResult]) -> Streak:
    """pieces（同一机台，按时间顺序）中最后一件所在的连续段。"""
    return streak_back((p.piece_id, p.main_defect) for p in reversed(pieces))


def _main_defect_counts(pieces: Iterable[PieceResult]) -> dict[str, int]:
    """各缺陷类别作为主缺陷的件数（6 类都有，未检出缺陷的件不计入）。"""
    counts = dict.fromkeys(CLASS_NAMES, 0)
    for piece in pieces:
        if piece.main_defect is not None:
            counts[piece.main_defect] += 1
    return counts


# ---------- 查询 ----------


class QualityQueries:
    """质检数据库的只读查询。engine 须为只读引擎（PRAGMA query_only 已打开），否则报 ValueError；它保存在私有属性中，
    对外只有查询方法（只读的保证见模块说明）。

    warning_streak 只用于在输出中说明缺陷预警规则（连续几件触发），不参与查询；bucket_minutes 为 machine_trend
    默认每桶的分钟数。
    """

    def __init__(self, engine: Engine, warning_streak: int = 3, bucket_minutes: float = DEFAULT_BUCKET_MINUTES):
        if not is_query_only(engine):
            raise ValueError("QualityQueries 只接受只读引擎（SqliteDatabase.readonly_engine）")
        self._engine = engine
        self._warning_streak = warning_streak
        self._bucket_width = _bucket_width(bucket_minutes)

    @classmethod
    def from_path(cls, path: str | Path, warning_streak: int = 3,
                  bucket_minutes: float = DEFAULT_BUCKET_MINUTES) -> "QualityQueries":
        """以只读方式打开已有的数据库文件；文件不存在时报 FileNotFoundError。"""
        return cls(SqliteDatabase(path).readonly_engine(), warning_streak, bucket_minutes)

    def close(self) -> None:
        self._engine.dispose()

    def _warning_rule(self) -> str:
        return (f"同一机台连续 {self._warning_streak} 件的主缺陷（置信度最高的框）为同一缺陷类别时触发一次缺陷预警；"
                f"连续段延长时只更新连续件数，出现其他主缺陷或未检出缺陷的一件后，才能再次触发")

    def pieces(self, machine_id: int | None = None) -> list[dict]:
        """每件的主缺陷（不限条数，按机台、时间顺序）：PieceResult.to_dict() 的列表。"""
        machine_id = _machine(machine_id)
        with self._engine.connect() as conn:
            _require_machine(conn, machine_id)
            return [p.to_dict() for p in _load_pieces(conn, machine_id)]

    def defect_counts(self, machine_id: int | None = None, start: datetime | str | None = None,
                      end: datetime | str | None = None) -> dict:
        """按缺陷类别统计：每类的检出框数 n_boxes（即该类的检测记录数）与含该类缺陷的件数 n_pieces。

        by_class 含全部 6 类，按 n_pieces、n_boxes 从多到少排列；most_common 为 n_pieces 最多的类别（并列时有多个，
        没有检出框时为空）。n_pieces_without_defect 为未检出缺陷的件数。
        """
        machine_id = _machine(machine_id)
        start, end = _time_range(start, end)
        conditions = _record_conditions(machine_id, start, end)
        record = InspectionRecord
        with self._engine.connect() as conn:
            _require_machine(conn, machine_id)
            totals = conn.execute(
                select(func.count(distinct(record.piece_id)), func.count(record.defect_class),
                       func.min(record.timestamp), func.max(record.timestamp)).where(*conditions)
            ).one()
            n_clean = conn.execute(
                select(func.count(distinct(record.piece_id))).where(*conditions, record.defect_class.is_(None))
            ).scalar_one()
            rows = conn.execute(
                select(record.defect_class, func.count(), func.count(distinct(record.piece_id)))
                .where(*conditions, record.defect_class.is_not(None)).group_by(record.defect_class)
            ).all()
        found = {name: (n_boxes, n_pieces) for name, n_boxes, n_pieces in rows}
        by_class = [
            {"defect_class": name, "defect_class_zh": CLASS_ZH[name],
             "n_boxes": found.get(name, (0, 0))[0], "n_pieces": found.get(name, (0, 0))[1]}
            for name in CLASS_NAMES
        ]
        by_class.sort(key=lambda c: (-c["n_pieces"], -c["n_boxes"]))  # 稳定排序：并列时按类别 ID
        top = by_class[0]["n_pieces"]
        return {
            "machine_id": machine_id, "start": format_time(start), "end": format_time(end),
            "first_time": format_time(totals[2]), "last_time": format_time(totals[3]),
            "n_pieces": totals[0], "n_pieces_without_defect": n_clean, "n_boxes": totals[1],
            "most_common": [c["defect_class"] for c in by_class if top > 0 and c["n_pieces"] == top],
            "by_class": by_class,
            "note": "n_boxes 为该类的检出框数（检测记录数），n_pieces 为含该类缺陷的件数；一件可含多类缺陷，"
                    "各类 n_pieces 之和可能大于件数。时间范围左闭右开",
        }

    def machine_trend(self, machine_id: int, bucket_minutes: float | None = None, last_buckets: int = 6) -> dict:
        """machine_id 号机台近期按时间分桶的主缺陷构成。

        桶从该机台最新一件的时间戳 T 往回划分，每桶 bucket_minutes 分钟（取整到秒；None 时取构造时的默认值），
        左开右闭：最后一桶为 (T − 桶长, T]，前一桶为 (T − 2 × 桶长, T − 桶长]，依此类推，直到包含该机台第一件的
        最早一桶（partial 为 true：时间窗的开头早于第一件，件数可能较少）。返回最近 last_buckets 个桶，按时间顺序；
        中间没有件的桶也列出（n_pieces 为 0，占比为 null）。

        每桶给出起止时间、件数、桶内件序号的范围、未检出缺陷的件数，以及各缺陷类别作为主缺陷的件数
        main_defect_counts 与占比 main_defect_share（分母为该桶件数，含未检出缺陷的件）。
        """
        machine_id = _machine(machine_id, required=True)
        width = self._bucket_width if bucket_minutes is None else _bucket_width(bucket_minutes)
        last_buckets = _bounded(last_buckets, "last_buckets", 1, MAX_TREND_BUCKETS)
        with self._engine.connect() as conn:
            _require_machine(conn, machine_id)
            pieces = _load_pieces(conn, machine_id)
        newest, oldest = pieces[-1].timestamp, pieces[0].timestamp
        n_buckets = (newest - oldest) // width + 1
        groups: dict[int, list[PieceResult]] = defaultdict(list)   # 键为从最后一桶往回数的序号，0 为最后一桶
        for piece in pieces:
            groups[(newest - piece.timestamp) // width].append(piece)
        buckets = []
        for back in reversed(range(min(n_buckets, last_buckets))):
            group = groups.get(back, [])
            n = len(group)
            counts = _main_defect_counts(group)
            end = newest - back * width
            buckets.append({
                "start_time": format_time(end - width), "end_time": format_time(end),
                "partial": back == n_buckets - 1,
                "n_pieces": n,
                "first_piece_seq": group[0].machine_seq if group else None,
                "last_piece_seq": group[-1].machine_seq if group else None,
                "n_without_defect": sum(p.main_defect is None for p in group),
                "main_defect_counts": counts,
                "main_defect_share": {k: round(v / n, SHARE_DECIMALS) if n else None for k, v in counts.items()},
            })
        return {
            "machine_id": machine_id, "bucket_minutes": width.total_seconds() / 60,
            "first_time": format_time(oldest), "last_time": format_time(newest),
            "n_pieces": len(pieces), "n_buckets": n_buckets, "returned": len(buckets), "buckets": buckets,
            "current_streak": _current_streak(pieces).to_dict(),
            "class_names_zh": dict(CLASS_ZH),
            "note": "桶从该机台最新一件的时间（last_time）往回划分，每桶左开右闭 (start_time, end_time]，最后一桶的 "
                    "end_time 即 last_time；partial 为 true 的是包含该机台第一件的最早一桶，时间窗不满。n_buckets 为全部桶数，"
                    "只返回最近 returned 个。主缺陷为一件中置信度最高的框，占比的分母为该桶件数（含未检出缺陷的件），"
                    "没有件的桶占比为 null；first_piece_seq、last_piece_seq 为桶内第一件、最后一件是该机台的第几件",
        }

    def recent_warnings(self, limit: int = 10, machine_id: int | None = None) -> dict:
        """最近的缺陷预警（触发时间从新到旧），最多 limit 条；total 为符合条件的总条数。

        ongoing 为 true 表示该机台最近一件仍在这段连续段中（连续段尚未中断）。
        """
        limit = _bounded(limit, "limit", 1, MAX_WARNING_LIMIT)
        machine_id = _machine(machine_id)
        record, warning = InspectionRecord, DefectWarning
        conditions = [] if machine_id is None else [warning.machine_id == machine_id]
        last_time = select(record.timestamp).where(record.piece_id == warning.last_piece_id).limit(1).scalar_subquery()
        latest_piece = select(func.max(record.piece_id)).where(record.machine_id == warning.machine_id).scalar_subquery()
        with self._engine.connect() as conn:
            _require_machine(conn, machine_id)
            total = conn.execute(select(func.count()).select_from(warning).where(*conditions)).scalar_one()
            rows = conn.execute(
                select(warning.id, warning.machine_id, warning.defect_class, warning.triggered_at,
                       warning.streak_length, warning.first_piece_id, warning.last_piece_id, warning.cause_summary,
                       last_time.label("last_time"), (latest_piece == warning.last_piece_id).label("ongoing"))
                .where(*conditions).order_by(warning.triggered_at.desc(), warning.id.desc()).limit(limit)
            ).all()
        warnings = [{
            "warning_id": row.id, "machine_id": row.machine_id,
            "defect_class": row.defect_class, "defect_class_zh": CLASS_ZH[row.defect_class],
            "triggered_at": format_time(row.triggered_at), "streak_length": row.streak_length,
            "first_piece_id": row.first_piece_id, "last_piece_id": row.last_piece_id,
            "last_piece_time": format_time(parse_time(row.last_time)),
            "ongoing": bool(row.ongoing), "cause_summary": row.cause_summary,
        } for row in rows]
        return {"machine_id": machine_id, "total": total, "returned": len(warnings),
                "warning_streak": self._warning_streak, "rule": self._warning_rule(), "warnings": warnings}

    def list_records(self, machine_id: int | None = None, defect_class: str | None = None,
                     start: datetime | str | None = None, end: datetime | str | None = None, limit: int = 20) -> dict:
        """按条件列出检测记录（时间从新到旧），最多 limit 条；total 为符合条件的总条数。

        defect_class 为缺陷类别（英文或中文名），"none" 表示未检出缺陷的记录。
        """
        machine_id = _machine(machine_id)
        start, end = _time_range(start, end)
        limit = _bounded(limit, "limit", 1, MAX_LIST_LIMIT)
        record = InspectionRecord
        conditions = _record_conditions(machine_id, start, end)
        name = None if defect_class is None else resolve_defect_class(defect_class, allow_none=True)
        if name == NO_DEFECT:
            conditions.append(record.defect_class.is_(None))
        elif name is not None:
            conditions.append(record.defect_class == name)
        with self._engine.connect() as conn:
            _require_machine(conn, machine_id)
            total = conn.execute(select(func.count()).select_from(record).where(*conditions)).scalar_one()
            rows = conn.execute(
                select(record.id, record.piece_id, record.machine_id, record.timestamp, record.image_id,
                       record.defect_class, record.confidence, record.x1, record.y1, record.x2, record.y2)
                .where(*conditions)
                .order_by(record.timestamp.desc(), record.piece_id.desc(), record.confidence.desc(), record.id)
                .limit(limit)
            ).all()
        records = [{
            "record_id": row.id, "piece_id": row.piece_id, "machine_id": row.machine_id,
            "timestamp": format_time(row.timestamp), "image_id": row.image_id,
            "defect_class": row.defect_class, "defect_class_zh": CLASS_ZH.get(row.defect_class),
            "confidence": _round(row.confidence, CONFIDENCE_DECIMALS),
            "box": None if row.defect_class is None else [_round(v, COORD_DECIMALS) for v in (row.x1, row.y1, row.x2, row.y2)],
        } for row in rows]
        return {
            "machine_id": machine_id, "defect_class": name, "start": format_time(start), "end": format_time(end),
            "total": total, "returned": len(records), "records": records,
            "note": "一件检出多个框时有多条检测记录（piece_id 相同）；未检出缺陷的件有一条 defect_class 为 null 的记录。"
                    "box 为原图像素坐标 [x1, y1, x2, y2]。时间范围左闭右开",
        }

    def machine_summary(self) -> dict:
        """各机台的统计（看板用）：件数、有缺陷的件数、检出框数、各缺陷类别作为主缺陷的件数、缺陷预警数、
        首末件时间与当前连续段（最后一件的主缺陷及其连续件数）。"""
        with self._engine.connect() as conn:
            pieces = _load_pieces(conn)
            n_warnings = dict(conn.execute(
                select(DefectWarning.machine_id, func.count()).group_by(DefectWarning.machine_id)).all())
        by_machine: dict[int, list[PieceResult]] = defaultdict(list)
        for piece in pieces:
            by_machine[piece.machine_id].append(piece)
        machines = []
        for machine_id in sorted(set(by_machine) | set(n_warnings)):
            group = by_machine.get(machine_id, [])
            machines.append({
                "machine_id": machine_id, "n_pieces": len(group),
                "n_defective_pieces": sum(p.main_defect is not None for p in group),
                "n_boxes": sum(p.n_boxes for p in group),
                "main_defect_counts": _main_defect_counts(group),
                "n_warnings": n_warnings.get(machine_id, 0),
                "first_time": format_time(group[0].timestamp) if group else None,
                "last_time": format_time(group[-1].timestamp) if group else None,
                "current_streak": _current_streak(group).to_dict(),
            })
        return {"n_pieces": len(pieces), "n_warnings": sum(n_warnings.values()),
                "warning_streak": self._warning_streak, "machines": machines, "class_names_zh": dict(CLASS_ZH)}
