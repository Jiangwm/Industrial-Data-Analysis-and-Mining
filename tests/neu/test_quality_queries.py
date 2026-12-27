"""S3 质检服务的只读查询：在手工构造的检测记录上检查各查询工具的统计，以及查询层无法修改或删除数据。"""

import hashlib
import json

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import DatabaseError

from idam.neu.metadata import CLASS_NAMES
from idam.neu.quality import QUERY_TOOLS, LineSettings, QualityQueries, SqliteDatabase

SCRATCHES, INCLUSION, PATCHES = "scratches", "inclusion", "patches"

# 第 n 件的时间戳为 08:00 + n 分钟
PIECES = [
    (1, SCRATCHES),                                    # 1
    (2, [(INCLUSION, 0.8), (INCLUSION, 0.7)]),         # 2
    (1, [(INCLUSION, 0.85), (SCRATCHES, 0.6)]),        # 3  主缺陷为夹杂
    (2, None),                                         # 4  未检出
    (1, [(SCRATCHES, 0.95)]),                          # 5
    (1, SCRATCHES),                                    # 6
    (1, [(SCRATCHES, 0.8)]),                           # 7  1 号机台划痕连续 3 件（5~7）→ 缺陷预警
    (2, [(PATCHES, 0.7)]),                             # 8
    (2, [(PATCHES, 0.75)]),                            # 9
    (2, [(PATCHES, 0.8)]),                             # 10 2 号机台斑块连续 3 件（8~10）→ 缺陷预警
    (1, None),                                         # 11 1 号机台的连续段中断
]


def fill(plant):
    plant.produce(*PIECES)
    return plant


@pytest.fixture
def filled(plant):
    return fill(plant())


def counts_of(**counts) -> dict[str, int]:
    return {name: counts.get(name, 0) for name in CLASS_NAMES}


def test_defect_counts_over_all_records(filled):
    counts = filled.queries.defect_counts()

    assert (counts["n_pieces"], counts["n_pieces_without_defect"], counts["n_boxes"]) == (11, 2, 11)
    assert [(c["defect_class"], c["n_boxes"], c["n_pieces"]) for c in counts["by_class"]] == [
        (SCRATCHES, 5, 5), (PATCHES, 3, 3), (INCLUSION, 3, 2), ("crazing", 0, 0), ("pitted_surface", 0, 0),
        ("rolled-in_scale", 0, 0)]
    assert counts["most_common"] == [SCRATCHES]
    assert counts["by_class"][0]["defect_class_zh"] == "划痕"
    assert (counts["first_time"], counts["last_time"]) == (filled.time(1), filled.time(11))


def test_defect_counts_limited_by_machine_and_time_range(filled):
    machine = filled.queries.defect_counts(machine_id=2)
    assert (machine["n_pieces"], machine["n_pieces_without_defect"], machine["n_boxes"]) == (5, 1, 5)
    assert machine["most_common"] == [PATCHES]

    # [08:03, 08:07)：第 3~6 件，左闭右开
    window = filled.queries.defect_counts(start=filled.time(3), end="2026-12-28T08:07")
    assert (window["n_pieces"], window["n_pieces_without_defect"], window["n_boxes"]) == (4, 1, 4)
    by_class = {c["defect_class"]: (c["n_boxes"], c["n_pieces"]) for c in window["by_class"]}
    assert by_class[SCRATCHES] == (3, 3) and by_class[INCLUSION] == (1, 1)
    assert (window["start"], window["end"]) == (filled.time(3), filled.time(7))
    # 带时区的时间去掉时区后按钟面时间比较
    assert filled.queries.defect_counts(start="2026-12-28T08:03:00+08:00", end="2026-12-28T08:07:00Z")["n_pieces"] == 4

    both = filled.queries.defect_counts(machine_id=1, start=filled.time(5))
    assert both["n_pieces"] == 4 and both["most_common"] == [SCRATCHES]

    empty = filled.queries.defect_counts(machine_id=2, start=filled.time(11))   # 机台已有记录，只是时间范围内没有
    assert (empty["n_pieces"], empty["most_common"], empty["first_time"]) == (0, [], None)


# ---------- 趋势 ----------


def test_machine_trend_buckets_are_anchored_at_the_newest_record_of_the_machine(filled):
    # 1 号机台的件：1 划痕（08:01）、3 夹杂（08:03）、5~7 划痕、11 未检出（08:11，最新）
    trend = filled.queries.machine_trend(1, bucket_minutes=4, last_buckets=10)

    assert (trend["machine_id"], trend["bucket_minutes"], trend["n_pieces"]) == (1, 4.0, 6)
    assert (trend["first_time"], trend["last_time"], trend["n_buckets"], trend["returned"]) == (
        filled.time(1), filled.time(11), 3, 3)
    oldest, middle, newest = trend["buckets"]   # 按时间顺序
    # 最后一桶 (08:07, 08:11] 以 1 号机台的最新一件结尾，只有第 11 件（2 号机台的第 8~10 件不算）
    assert (newest["start_time"], newest["end_time"], newest["n_pieces"], newest["n_without_defect"]) == (
        filled.time(7), filled.time(11), 1, 1)
    assert newest["main_defect_counts"] == counts_of() and newest["main_defect_share"][SCRATCHES] == 0.0
    assert (newest["first_piece_seq"], newest["last_piece_seq"], newest["partial"]) == (6, 6, False)
    # (08:03, 08:07]：左开右闭，08:03 的第 3 件属于前一桶
    assert (middle["start_time"], middle["end_time"], middle["n_pieces"]) == (filled.time(3), filled.time(7), 3)
    assert middle["main_defect_counts"] == counts_of(scratches=3) and middle["main_defect_share"][SCRATCHES] == 1.0
    assert trend["current_streak"] == {"defect_class": None, "defect_class_zh": None, "length": 0}


def test_machine_trend_oldest_bucket_is_partial_and_last_buckets_limits_the_output(filled):
    trend = filled.queries.machine_trend(1, bucket_minutes=4, last_buckets=10)

    oldest = trend["buckets"][0]   # (07:59, 08:03]：时间窗开头早于第一件（08:01）
    assert (oldest["start_time"], oldest["end_time"], oldest["partial"]) == (filled.time(-1), filled.time(3), True)
    assert (oldest["n_pieces"], oldest["first_piece_seq"], oldest["last_piece_seq"]) == (2, 1, 2)
    assert oldest["main_defect_counts"] == counts_of(scratches=1, inclusion=1)
    assert (oldest["main_defect_share"][SCRATCHES], oldest["main_defect_share"][INCLUSION]) == (0.5, 0.5)
    assert [b["partial"] for b in trend["buckets"]] == [True, False, False]

    recent = filled.queries.machine_trend(1, bucket_minutes=4, last_buckets=2)
    assert (recent["n_buckets"], recent["returned"]) == (3, 2)
    assert recent["buckets"] == trend["buckets"][1:] and not any(b["partial"] for b in recent["buckets"])


def test_machine_trend_lists_empty_buckets_and_the_current_streak(filled):
    # 2 号机台的件：2 夹杂、4 未检出、8~10 斑块；每桶 2 分钟，(08:04, 08:06] 中没有件
    trend = filled.queries.machine_trend(2, bucket_minutes=2, last_buckets=10)

    assert [(b["end_time"], b["n_pieces"]) for b in trend["buckets"]] == [
        (filled.time(2), 1), (filled.time(4), 1), (filled.time(6), 0), (filled.time(8), 1), (filled.time(10), 2)]
    empty = trend["buckets"][2]
    assert (empty["first_piece_seq"], empty["n_without_defect"]) == (None, 0)
    assert set(empty["main_defect_share"].values()) == {None}
    assert trend["buckets"][-1]["main_defect_share"][PATCHES] == 1.0
    assert trend["current_streak"] == {"defect_class": PATCHES, "defect_class_zh": "斑块", "length": 3}


def test_machine_trend_default_bucket_is_ten_production_intervals(filled, plant):
    trend = filled.queries.machine_trend(1)   # 默认 interval_s = 60 → 每桶 10 分钟，最近 6 桶

    assert trend["bucket_minutes"] == 10.0
    assert [(b["start_time"], b["end_time"], b["n_pieces"], b["partial"]) for b in trend["buckets"]] == [
        ("2026-12-28 07:51:00", filled.time(1), 1, True), (filled.time(1), filled.time(11), 5, False)]

    faster = plant(line=LineSettings(interval_s=30))
    faster.produce((1, SCRATCHES))
    assert faster.queries.machine_trend(1)["bucket_minutes"] == 5.0


# ---------- 其他查询 ----------


def test_recent_warnings_newest_first(filled):
    warnings = filled.queries.recent_warnings()

    assert (warnings["total"], warnings["returned"], warnings["warning_streak"]) == (2, 2, 3)
    newest, older = warnings["warnings"]
    assert (newest["machine_id"], newest["defect_class"], newest["triggered_at"], newest["ongoing"]) == (
        2, PATCHES, filled.time(10), True)
    assert (older["machine_id"], older["defect_class"], older["triggered_at"], older["ongoing"]) == (
        1, SCRATCHES, filled.time(7), False)
    assert (older["first_piece_id"], older["last_piece_id"], older["streak_length"]) == (5, 7, 3)

    latest = filled.queries.recent_warnings(limit=1)
    assert (latest["total"], latest["returned"], latest["warnings"][0]["machine_id"]) == (2, 1, 2)
    assert [w["machine_id"] for w in filled.queries.recent_warnings(machine_id=1)["warnings"]] == [1]


def test_list_records_by_conditions(filled):
    q = filled.queries

    machine = q.list_records(machine_id=1)
    assert machine["total"] == 7
    assert [(r["piece_id"], r["defect_class"]) for r in machine["records"]] == [
        (11, None), (7, SCRATCHES), (6, SCRATCHES), (5, SCRATCHES), (3, INCLUSION), (3, SCRATCHES),
        (1, SCRATCHES)]   # 新的在前，同一件按置信度

    limited = q.list_records(machine_id=1, limit=3)
    assert (limited["total"], limited["returned"]) == (7, 3)

    scratches = q.list_records(defect_class="划痕")   # 中文名也可以
    assert scratches["defect_class"] == SCRATCHES and scratches["total"] == 5
    assert {r["defect_class_zh"] for r in scratches["records"]} == {"划痕"}

    assert [r["piece_id"] for r in q.list_records(defect_class="none")["records"]] == [11, 4]
    assert [r["piece_id"] for r in q.list_records(start=filled.time(5), end=filled.time(8))["records"]] == [7, 6, 5]
    assert [r["confidence"] for r in q.list_records(machine_id=2, defect_class=INCLUSION)["records"]] == [0.8, 0.7]


def test_machine_summary_for_the_dashboard(filled):
    summary = filled.queries.machine_summary()

    assert (summary["n_pieces"], summary["n_warnings"]) == (11, 2)
    one, two = summary["machines"]
    assert (one["machine_id"], one["n_pieces"], one["n_defective_pieces"], one["n_boxes"], one["n_warnings"]) == (
        1, 6, 5, 6, 1)
    assert one["main_defect_counts"] == counts_of(scratches=4, inclusion=1)
    assert (one["first_time"], one["last_time"], one["current_streak"]["length"]) == (filled.time(1), filled.time(11), 0)
    assert (two["n_pieces"], two["n_defective_pieces"], two["n_boxes"]) == (5, 4, 5)
    assert two["main_defect_counts"][PATCHES] == 3 and two["current_streak"]["length"] == 3


def test_pieces_lists_the_main_defect_of_every_piece(filled):
    pieces = filled.queries.pieces()

    assert [p["piece_id"] for p in pieces] == [1, 3, 5, 6, 7, 11, 2, 4, 8, 9, 10]   # 按机台、时间
    third = pieces[1]
    assert (third["machine_seq"], third["main_defect"], third["main_confidence"], third["n_boxes"]) == (2, INCLUSION, 0.85, 2)
    assert third["defect_classes"] == [INCLUSION, SCRATCHES]
    assert [p["piece_id"] for p in filled.queries.pieces(machine_id=2)] == [2, 4, 8, 9, 10]


def test_query_outputs_are_json_ready(filled):
    q = filled.queries
    for output in (q.defect_counts(), q.machine_trend(2, bucket_minutes=2, last_buckets=10), q.recent_warnings(),
                   q.list_records(), q.machine_summary(), q.pieces()):
        json.dumps(output, allow_nan=False)


@pytest.mark.parametrize("call", [
    lambda q: q.machine_trend(4),
    lambda q: q.defect_counts(machine_id=4),
    lambda q: q.recent_warnings(machine_id=4),
    lambda q: q.list_records(machine_id=4),
    lambda q: q.pieces(machine_id=4),
])
def test_unknown_machine_is_reported_by_every_query(filled, call):
    with pytest.raises(ValueError, match="没有 4 号机台的检测记录（已有检测记录的机台为 1、2）"):
        call(filled.queries)


def test_unknown_machine_on_an_empty_database(plant):
    with pytest.raises(ValueError, match="没有 1 号机台的检测记录（数据库中还没有检测记录）"):
        plant().queries.machine_trend(1)


@pytest.mark.parametrize("call, message", [
    (lambda q: q.defect_counts(start="昨天"), "ISO 8601"),
    (lambda q: q.defect_counts(start="2026-12-28 09:00", end="2026-12-28 08:00"), "早于"),
    (lambda q: q.list_records(defect_class="裂纹"), "未知的缺陷类别"),
    (lambda q: q.defect_counts(machine_id=0), "机台编号"),
    (lambda q: q.machine_trend("三号"), "机台编号"),
    (lambda q: q.machine_trend(None), "machine_id"),
    (lambda q: q.machine_trend(1, bucket_minutes=0), "bucket_minutes"),
    (lambda q: q.machine_trend(1, bucket_minutes="十分钟"), "bucket_minutes"),
    (lambda q: q.machine_trend(1, bucket_minutes=float("nan")), "bucket_minutes"),
    (lambda q: q.machine_trend(1, last_buckets=0), "last_buckets"),
    (lambda q: q.list_records(limit=0), "limit"),
])
def test_invalid_query_arguments_are_reported(filled, call, message):
    with pytest.raises(ValueError, match=message):
        call(filled.queries)


# ---------- 只读 ----------

WRITES = [
    "INSERT INTO inspection_records (piece_id, machine_id, timestamp, image_id) VALUES (99, 1, '2026-12-28 09:00:00', 'x')",
    "UPDATE inspection_records SET defect_class = 'crazing'",
    "DELETE FROM inspection_records",
    "DELETE FROM defect_warnings",
    "UPDATE defect_warnings SET streak_length = 0",
    "DROP TABLE defect_warnings",
    "CREATE TABLE extra (x INTEGER)",
    "PRAGMA query_only = OFF",
]


def snapshot(queries: QualityQueries) -> tuple:
    return (queries.list_records(limit=1000), queries.recent_warnings(limit=1000), queries.machine_summary())


def attempt_writes(engine: Engine) -> None:
    """通过只读引擎（与 QualityQueries 所用的同一种连接）执行写语句，每条都应报错。"""
    try:
        for sql in WRITES:
            with engine.connect() as conn:
                with pytest.raises(DatabaseError):
                    conn.execute(text(sql))
                    conn.commit()
    finally:
        engine.dispose()


def test_query_layer_cannot_modify_or_delete_a_database_file(tmp_path, plant):
    db = tmp_path / "quality.db"
    fill(plant(db=db))
    digest = hashlib.sha256(db.read_bytes()).hexdigest()
    queries = QualityQueries.from_path(db)
    before = snapshot(queries)

    attempt_writes(SqliteDatabase(db).readonly_engine())
    for name in QUERY_TOOLS:   # 调用全部查询工具
        getattr(queries, name)(1) if name == "machine_trend" else getattr(queries, name)()

    assert snapshot(queries) == before
    queries.close()
    assert hashlib.sha256(db.read_bytes()).hexdigest() == digest


def test_service_queries_on_the_in_memory_database_are_read_only(filled):
    before = snapshot(filled.queries)

    attempt_writes(filled.service.database.readonly_engine())   # 内存库：query_only 与授权回调，没有 mode=ro

    assert snapshot(filled.queries) == before
    filled.produce((3, SCRATCHES))   # 服务自己的写连接不受影响
    assert filled.queries.defect_counts()["n_pieces"] == 12


def test_queries_refuse_a_writable_engine_and_a_missing_file(tmp_path):
    writable = SqliteDatabase(tmp_path / "w.db").writer_engine()
    with pytest.raises(ValueError, match="只读"):
        QualityQueries(writable)
    writable.dispose()

    with pytest.raises(FileNotFoundError, match="quality run"):
        QualityQueries.from_path(tmp_path / "missing.db")
    assert not (tmp_path / "missing.db").exists()


def test_query_layer_exposes_only_the_query_methods(plant):
    queries = plant().queries

    public = {name for name in dir(queries) if not name.startswith("_")}
    assert public == {*QUERY_TOOLS, "pieces", "from_path", "close"}   # 没有公开的引擎或连接
