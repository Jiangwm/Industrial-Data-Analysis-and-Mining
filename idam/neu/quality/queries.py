"""质检数据库的只读查询（质检智能体的查询工具，工单 #15 包装成 LangChain 工具）。

QualityQueries 只持有只读引擎（SqliteDatabase.readonly_engine：mode=ro、query_only 与授权回调），构造时检查
PRAGMA query_only 已打开；每个方法只执行预先写好的 SELECT，参数经过校验后作为绑定参数传入，不接受 SQL 文本。

查询工具（QUERY_TOOLS，返回可直接写成 JSON 的 dict，时间为 "YYYY-MM-DD HH:MM:SS" 字符串）：
    defect_counts(machine_id, start, end)          按缺陷类别统计检出框数与件数
    machine_trend(machine_id, bucket_size, last_buckets)   某机台按件分桶的主缺陷构成
    recent_warnings(limit, machine_id)             最近的缺陷预警
    list_records(machine_id, defect_class, start, end, limit)   按条件列出检测记录（新的在前）
    machine_summary()                              各机台的件数、主缺陷构成、缺陷预警数与当前连续段（看板用）
pieces(machine_id) 返回每件的主缺陷，不限条数，供命令行汇总与看板使用，不作为大模型工具。

约定：
- 一件的主缺陷为置信度最高的框（同分取先写入的，即检测器输出中靠前的框）；未检出缺陷的件主缺陷为 None。
- 时间范围为左闭右开 [start, end)，start、end 可省略，接受 datetime 或 ISO 8601 字符串（如 "2026-12-28 08:30"）。
- 缺陷类别参数接受英文名（scratches）或中文名（划痕）；list_records 的 defect_class = "none" 表示未检出缺陷的记录。
- 输出中置信度保留 4 位小数、坐标 1 位、占比 4 位。
"""

from collections import defaultdict
from datetime import datetime
from pathlib import Path

from sqlalchemy import Engine, distinct, func, select

from idam.neu.metadata import CLASS_NAMES, CLASS_ZH
from idam.neu.quality.db import DefectWarning, InspectionRecord, SqliteDatabase, is_query_only

QUERY_TOOLS = ("defect_counts", "machine_trend", "recent_warnings", "list_records", "machine_summary")
NO_DEFECT = "none"
MAX_LIST_LIMIT = 1000      # 只为防止误传过大的 limit；交给大模型的工具（工单 #15）另行限制条数
MAX_WARNING_LIMIT = 1000
CONFIDENCE_DECIMALS, COORD_DECIMALS, SHARE_DECIMALS = 4, 1, 4
_ZH_TO_NAME = {zh: name for name, zh in CLASS_ZH.items()}

R, W = InspectionRecord, DefectWarning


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


def _time_range(start, end) -> tuple[datetime | None, datetime | None]:
    start, end = parse_time(start), parse_time(end)
    if start is not None and end is not None and start >= end:
        raise ValueError(f"开始时间 {format_time(start)} 应早于结束时间 {format_time(end)}")
    return start, end


def _record_conditions(machine_id: int | None, start: datetime | None, end: datetime | None) -> list:
    conditions = []
    if machine_id is not None:
        conditions.append(R.machine_id == machine_id)
    if start is not None:
        conditions.append(R.timestamp >= start)
    if end is not None:
        conditions.append(R.timestamp < end)
    return conditions


def _round(value: float | None, decimals: int) -> float | None:
    return None if value is None else round(float(value), decimals)


def _zero_counts() -> dict[str, int]:
    return {name: 0 for name in CLASS_NAMES}


def _streak(pieces: list[dict]) -> dict:
    """pieces（同一机台，按时间顺序）末尾的连续段：最后一件的主缺陷与连续件数；最后一件未检出缺陷时长度为 0。"""
    main = pieces[-1]["main_defect"] if pieces else None
    length = 0
    if main is not None:
        for piece in reversed(pieces):
            if piece["main_defect"] != main:
                break
            length += 1
    return {"defect_class": main, "defect_class_zh": CLASS_ZH.get(main), "length": length}


# ---------- 查询 ----------


class QualityQueries:
    """质检数据库的只读查询。engine 须为只读引擎（PRAGMA query_only 已打开），否则报 ValueError。

    warning_streak 只用于在输出中说明缺陷预警规则（连续几件触发），不参与查询。
    """

    def __init__(self, engine: Engine, warning_streak: int = 3):
        if not is_query_only(engine):
            raise ValueError("QualityQueries 只接受只读引擎（SqliteDatabase.readonly_engine）")
        self.engine = engine
        self.warning_streak = warning_streak

    @classmethod
    def from_path(cls, path: str | Path, warning_streak: int = 3) -> "QualityQueries":
        """以只读方式打开已有的数据库文件；文件不存在时报 FileNotFoundError。"""
        return cls(SqliteDatabase(path).readonly_engine(), warning_streak)

    def close(self) -> None:
        self.engine.dispose()

    @property
    def warning_rule(self) -> str:
        return (f"同一机台连续 {self.warning_streak} 件的主缺陷（置信度最高的框）为同一缺陷类别时触发一次缺陷预警；"
                f"连续段延长时只更新连续件数，出现其他主缺陷或未检出缺陷的一件后，才能再次触发")

    def _pieces(self, conn, machine_id: int | None = None) -> list[dict]:
        """每件一行（按机台、时间顺序）：主缺陷、置信度、检出框数、出现的缺陷类别与该机台的件序号。"""
        stmt = select(R.piece_id, R.machine_id, R.timestamp, R.image_id, R.defect_class, R.confidence)
        if machine_id is not None:
            stmt = stmt.where(R.machine_id == machine_id)
        stmt = stmt.order_by(R.machine_id, R.timestamp, R.piece_id, R.confidence.desc(), R.id)
        pieces, seq = [], defaultdict(int)
        for row in conn.execute(stmt):
            if pieces and pieces[-1]["piece_id"] == row.piece_id:
                if row.defect_class is not None:
                    pieces[-1]["n_boxes"] += 1
                    pieces[-1]["_classes"].add(row.defect_class)
                continue
            seq[row.machine_id] += 1
            pieces.append({
                "piece_id": row.piece_id, "machine_id": row.machine_id, "machine_seq": seq[row.machine_id],
                "timestamp": row.timestamp, "image_id": row.image_id,
                "main_defect": row.defect_class, "main_confidence": row.confidence,
                "n_boxes": int(row.defect_class is not None),
                "_classes": {row.defect_class} - {None},
            })
        return pieces

    @staticmethod
    def _piece_output(piece: dict) -> dict:
        out = {k: v for k, v in piece.items() if not k.startswith("_")}
        out["timestamp"] = format_time(piece["timestamp"])
        out["main_defect_zh"] = CLASS_ZH.get(piece["main_defect"])
        out["main_confidence"] = _round(piece["main_confidence"], CONFIDENCE_DECIMALS)
        out["defect_classes"] = [c for c in CLASS_NAMES if c in piece["_classes"]]
        return out

    def pieces(self, machine_id: int | None = None) -> list[dict]:
        """每件的主缺陷（不限条数，按机台、时间顺序）：piece_id、machine_id、machine_seq、timestamp、image_id、
        main_defect、main_defect_zh、main_confidence、n_boxes、defect_classes。"""
        machine_id = _machine(machine_id)
        with self.engine.connect() as conn:
            return [self._piece_output(p) for p in self._pieces(conn, machine_id)]

    def defect_counts(self, machine_id: int | None = None, start: datetime | str | None = None,
                      end: datetime | str | None = None) -> dict:
        """按缺陷类别统计：每类的检出框数 n_boxes（即该类的检测记录数）与含该类缺陷的件数 n_pieces。

        by_class 含全部 6 类，按 n_pieces、n_boxes 从多到少排列；most_common 为 n_pieces 最多的类别（并列时有多个，
        没有检出框时为空）。n_pieces_without_defect 为未检出缺陷的件数。
        """
        machine_id = _machine(machine_id)
        start, end = _time_range(start, end)
        conditions = _record_conditions(machine_id, start, end)
        with self.engine.connect() as conn:
            totals = conn.execute(
                select(func.count(distinct(R.piece_id)), func.count(R.defect_class), func.min(R.timestamp),
                       func.max(R.timestamp)).where(*conditions)
            ).one()
            n_clean = conn.execute(
                select(func.count(distinct(R.piece_id))).where(*conditions, R.defect_class.is_(None))
            ).scalar_one()
            rows = conn.execute(
                select(R.defect_class, func.count(), func.count(distinct(R.piece_id)))
                .where(*conditions, R.defect_class.is_not(None)).group_by(R.defect_class)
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

    def machine_trend(self, machine_id: int, bucket_size: int = 10, last_buckets: int | None = 6) -> dict:
        """machine_id 号机台按件分桶的主缺陷构成：该机台的第 1~bucket_size 件为第 1 桶，依此类推，返回最近
        last_buckets 个桶（None 为全部），按时间顺序。最后一桶可能不满（complete 为 false）。

        每桶给出各缺陷类别作为主缺陷的件数 main_defect_counts 与占比 main_defect_share（分母为该桶件数，含未检出缺陷的件），
        以及未检出缺陷的件数。
        """
        machine_id = _machine(machine_id, required=True)
        bucket_size = _bounded(bucket_size, "bucket_size", 1, 1000)
        if last_buckets is not None:
            last_buckets = _bounded(last_buckets, "last_buckets", 1, 1000)
        with self.engine.connect() as conn:
            pieces = self._pieces(conn, machine_id)
        groups: dict[int, list[dict]] = defaultdict(list)
        for piece in pieces:
            groups[(piece["machine_seq"] - 1) // bucket_size].append(piece)
        indices = sorted(groups)
        if last_buckets is not None:
            indices = indices[-last_buckets:]
        buckets = []
        for index in indices:
            group = groups[index]
            counts = _zero_counts()
            for piece in group:
                if piece["main_defect"] is not None:
                    counts[piece["main_defect"]] += 1
            buckets.append({
                "bucket": index + 1,
                "first_piece_seq": index * bucket_size + 1, "last_piece_seq": (index + 1) * bucket_size,
                "start_time": format_time(group[0]["timestamp"]), "end_time": format_time(group[-1]["timestamp"]),
                "n_pieces": len(group), "complete": len(group) == bucket_size,
                "n_without_defect": sum(p["main_defect"] is None for p in group),
                "main_defect_counts": counts,
                "main_defect_share": {k: round(v / len(group), SHARE_DECIMALS) for k, v in counts.items()},
            })
        return {
            "machine_id": machine_id, "bucket_size": bucket_size, "n_pieces": len(pieces),
            "n_buckets": len(groups), "buckets": buckets,
            "current_streak": _streak(pieces),
            "class_names_zh": dict(CLASS_ZH),
            "note": "第 k 桶为该机台的第 (k−1)×bucket_size+1 ~ k×bucket_size 件；主缺陷为一件中置信度最高的框，"
                    "占比的分母为该桶件数（含未检出缺陷的件）",
        }

    def recent_warnings(self, limit: int = 10, machine_id: int | None = None) -> dict:
        """最近的缺陷预警（触发时间从新到旧），最多 limit 条；total 为符合条件的总条数。

        ongoing 为 true 表示该机台最近一件仍在这段连续段中（连续段尚未中断）。
        """
        limit = _bounded(limit, "limit", 1, MAX_WARNING_LIMIT)
        machine_id = _machine(machine_id)
        conditions = [] if machine_id is None else [W.machine_id == machine_id]
        last_time = select(R.timestamp).where(R.piece_id == W.last_piece_id).limit(1).scalar_subquery()
        latest_piece = select(func.max(R.piece_id)).where(R.machine_id == W.machine_id).scalar_subquery()
        with self.engine.connect() as conn:
            total = conn.execute(select(func.count()).select_from(W).where(*conditions)).scalar_one()
            rows = conn.execute(
                select(W.id, W.machine_id, W.defect_class, W.triggered_at, W.streak_length, W.first_piece_id,
                       W.last_piece_id, W.cause_summary, last_time.label("last_time"),
                       (latest_piece == W.last_piece_id).label("ongoing"))
                .where(*conditions).order_by(W.triggered_at.desc(), W.id.desc()).limit(limit)
            ).all()
        warnings = [{
            "warning_id": row.id, "machine_id": row.machine_id,
            "defect_class": row.defect_class, "defect_class_zh": CLASS_ZH[row.defect_class],
            "triggered_at": format_time(row.triggered_at), "streak_length": row.streak_length,
            "first_piece_id": row.first_piece_id, "last_piece_id": row.last_piece_id,
            "last_piece_time": format_time(parse_time(row.last_time)),
            "ongoing": bool(row.ongoing), "cause_summary": row.cause_summary,
        } for row in rows]
        return {"machine_id": machine_id, "total": total, "returned": len(warnings), "warning_streak": self.warning_streak,
                "rule": self.warning_rule, "warnings": warnings}

    def list_records(self, machine_id: int | None = None, defect_class: str | None = None,
                     start: datetime | str | None = None, end: datetime | str | None = None, limit: int = 20) -> dict:
        """按条件列出检测记录（时间从新到旧），最多 limit 条；total 为符合条件的总条数。

        defect_class 为缺陷类别（英文或中文名），"none" 表示未检出缺陷的记录。
        """
        machine_id = _machine(machine_id)
        start, end = _time_range(start, end)
        limit = _bounded(limit, "limit", 1, MAX_LIST_LIMIT)
        conditions = _record_conditions(machine_id, start, end)
        name = None if defect_class is None else resolve_defect_class(defect_class, allow_none=True)
        if name == NO_DEFECT:
            conditions.append(R.defect_class.is_(None))
        elif name is not None:
            conditions.append(R.defect_class == name)
        with self.engine.connect() as conn:
            total = conn.execute(select(func.count()).select_from(R).where(*conditions)).scalar_one()
            rows = conn.execute(
                select(R.id, R.piece_id, R.machine_id, R.timestamp, R.image_id, R.defect_class, R.confidence,
                       R.x1, R.y1, R.x2, R.y2)
                .where(*conditions).order_by(R.timestamp.desc(), R.piece_id.desc(), R.confidence.desc(), R.id)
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
        with self.engine.connect() as conn:
            pieces = self._pieces(conn)
            n_warnings = dict(conn.execute(select(W.machine_id, func.count()).group_by(W.machine_id)).all())
        by_machine: dict[int, list[dict]] = defaultdict(list)
        for piece in pieces:
            by_machine[piece["machine_id"]].append(piece)
        machines = []
        for machine_id in sorted(set(by_machine) | set(n_warnings)):
            group = by_machine.get(machine_id, [])
            counts = _zero_counts()
            for piece in group:
                if piece["main_defect"] is not None:
                    counts[piece["main_defect"]] += 1
            machines.append({
                "machine_id": machine_id, "n_pieces": len(group),
                "n_defective_pieces": sum(p["main_defect"] is not None for p in group),
                "n_boxes": sum(p["n_boxes"] for p in group),
                "main_defect_counts": counts,
                "n_warnings": n_warnings.get(machine_id, 0),
                "first_time": format_time(group[0]["timestamp"]) if group else None,
                "last_time": format_time(group[-1]["timestamp"]) if group else None,
                "current_streak": _streak(group),
            })
        return {"n_pieces": len(pieces), "n_warnings": sum(n_warnings.values()), "warning_streak": self.warning_streak,
                "machines": machines, "class_names_zh": dict(CLASS_ZH)}
