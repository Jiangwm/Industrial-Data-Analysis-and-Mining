"""S3 质检服务的只读查询：在手工构造的检测记录上检查各查询工具的统计，以及查询层无法修改或删除数据。"""

import hashlib
import json

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DatabaseError

from idam.neu.detector import DetectedBox, ScriptedDetector
from idam.neu.metadata import CLASS_NAMES
from idam.neu.quality import QUERY_TOOLS, QualityQueries, QualityService, SqliteDatabase

S, I, P = "scratches", "inclusion", "patches"


def box(defect_class, confidence):
    return DetectedBox(defect_class, confidence, 10.0, 20.0, 60.0, 120.0)


# 第 n 件的时间戳为 08:00 + n 分钟
PIECES = [
    (1, [box(S, 0.9)]),                    # 1
    (2, [box(I, 0.8), box(I, 0.7)]),       # 2
    (1, [box(I, 0.85), box(S, 0.6)]),      # 3  主缺陷为夹杂
    (2, None),                             # 4  未检出
    (1, [box(S, 0.95)]),                   # 5
    (1, [box(S, 0.9)]),                    # 6
    (1, [box(S, 0.8)]),                    # 7  1 号机台划痕连续 3 件（5~7）→ 缺陷预警
    (2, [box(P, 0.7)]),                    # 8
    (2, [box(P, 0.75)]),                   # 9
    (2, [box(P, 0.8)]),                    # 10 2 号机台斑块连续 3 件（8~10）→ 缺陷预警
    (1, None),                             # 11 1 号机台的连续段中断
]


def fill(plant):
    plant.produce(*PIECES)
    return plant


@pytest.fixture
def filled(plant):
    return fill(plant())


def test_defect_counts_over_all_records(filled):
    counts = filled.queries.defect_counts()

    assert (counts["n_pieces"], counts["n_pieces_without_defect"], counts["n_boxes"]) == (11, 2, 11)
    assert [(c["defect_class"], c["n_boxes"], c["n_pieces"]) for c in counts["by_class"]] == [
        (S, 5, 5), (P, 3, 3), (I, 3, 2), ("crazing", 0, 0), ("pitted_surface", 0, 0), ("rolled-in_scale", 0, 0)]
    assert counts["most_common"] == [S]
    assert counts["by_class"][0]["defect_class_zh"] == "划痕"
    assert (counts["first_time"], counts["last_time"]) == (filled.time(1), filled.time(11))


def test_defect_counts_limited_by_machine_and_time_range(filled):
    machine = filled.queries.defect_counts(machine_id=2)
    assert (machine["n_pieces"], machine["n_pieces_without_defect"], machine["n_boxes"]) == (5, 1, 5)
    assert machine["most_common"] == [P]

    # [08:03, 08:07)：第 3~6 件，左闭右开
    window = filled.queries.defect_counts(start=filled.time(3), end="2026-12-28T08:07")
    assert (window["n_pieces"], window["n_pieces_without_defect"], window["n_boxes"]) == (4, 1, 4)
    by_class = {c["defect_class"]: (c["n_boxes"], c["n_pieces"]) for c in window["by_class"]}
    assert by_class[S] == (3, 3) and by_class[I] == (1, 1)
    assert (window["start"], window["end"]) == (filled.time(3), filled.time(7))
    # 带时区的时间去掉时区后按钟面时间比较
    assert filled.queries.defect_counts(start="2026-12-28T08:03:00+08:00", end="2026-12-28T08:07:00Z")["n_pieces"] == 4

    both = filled.queries.defect_counts(machine_id=1, start=filled.time(5))
    assert both["n_pieces"] == 4 and both["most_common"] == [S]

    empty = filled.queries.defect_counts(machine_id=4)
    assert (empty["n_pieces"], empty["most_common"], empty["first_time"]) == (0, [], None)


def test_machine_trend_buckets_pieces_of_one_machine(filled):
    trend = filled.queries.machine_trend(1, bucket_size=2, last_buckets=None)

    # 1 号机台的件：1 划痕、3 夹杂、5 划痕、6 划痕、7 划痕、11 未检出
    assert (trend["machine_id"], trend["n_pieces"], trend["n_buckets"]) == (1, 6, 3)
    first, second, third = trend["buckets"]
    assert (first["first_piece_seq"], first["last_piece_seq"], first["start_time"], first["end_time"]) == (
        1, 2, filled.time(1), filled.time(3))
    assert first["main_defect_counts"] == {name: {S: 1, I: 1}.get(name, 0) for name in CLASS_NAMES}
    assert (first["main_defect_share"][S], first["main_defect_share"][I]) == (0.5, 0.5)
    assert second["main_defect_share"][S] == 1.0 and second["complete"]
    assert (third["n_pieces"], third["n_without_defect"], third["main_defect_share"][S]) == (2, 1, 0.5)
    assert trend["current_streak"] == {"defect_class": None, "defect_class_zh": None, "length": 0}

    recent = filled.queries.machine_trend(1, bucket_size=4, last_buckets=1)
    (bucket,) = recent["buckets"]
    assert (bucket["bucket"], bucket["first_piece_seq"], bucket["n_pieces"], bucket["complete"]) == (2, 5, 2, False)

    other = filled.queries.machine_trend(2, bucket_size=3)
    assert other["buckets"][0]["main_defect_share"][I] == pytest.approx(0.3333)
    assert other["current_streak"] == {"defect_class": P, "defect_class_zh": "斑块", "length": 3}


def test_recent_warnings_newest_first(filled):
    warnings = filled.queries.recent_warnings()

    assert (warnings["total"], warnings["returned"], warnings["warning_streak"]) == (2, 2, 3)
    newest, older = warnings["warnings"]
    assert (newest["machine_id"], newest["defect_class"], newest["triggered_at"], newest["ongoing"]) == (2, P, filled.time(10), True)
    assert (older["machine_id"], older["defect_class"], older["triggered_at"], older["ongoing"]) == (1, S, filled.time(7), False)
    assert (older["first_piece_id"], older["last_piece_id"], older["streak_length"]) == (5, 7, 3)

    latest = filled.queries.recent_warnings(limit=1)
    assert (latest["total"], latest["returned"], latest["warnings"][0]["machine_id"]) == (2, 1, 2)
    assert [w["machine_id"] for w in filled.queries.recent_warnings(machine_id=1)["warnings"]] == [1]


def test_list_records_by_conditions(filled):
    q = filled.queries

    machine = q.list_records(machine_id=1)
    assert machine["total"] == 7
    assert [(r["piece_id"], r["defect_class"]) for r in machine["records"]] == [
        (11, None), (7, S), (6, S), (5, S), (3, I), (3, S), (1, S)]   # 新的在前，同一件按置信度

    limited = q.list_records(machine_id=1, limit=3)
    assert (limited["total"], limited["returned"]) == (7, 3)

    scratches = q.list_records(defect_class="划痕")   # 中文名也可以
    assert scratches["defect_class"] == S and scratches["total"] == 5
    assert {r["defect_class_zh"] for r in scratches["records"]} == {"划痕"}

    assert [r["piece_id"] for r in q.list_records(defect_class="none")["records"]] == [11, 4]
    assert [r["piece_id"] for r in q.list_records(start=filled.time(5), end=filled.time(8))["records"]] == [7, 6, 5]
    assert [r["confidence"] for r in q.list_records(machine_id=2, defect_class=I)["records"]] == [0.8, 0.7]


def test_machine_summary_for_the_dashboard(filled):
    summary = filled.queries.machine_summary()

    assert (summary["n_pieces"], summary["n_warnings"]) == (11, 2)
    one, two = summary["machines"]
    assert (one["machine_id"], one["n_pieces"], one["n_defective_pieces"], one["n_boxes"], one["n_warnings"]) == (1, 6, 5, 6, 1)
    assert one["main_defect_counts"] == {name: {S: 4, I: 1}.get(name, 0) for name in CLASS_NAMES}
    assert (one["first_time"], one["last_time"], one["current_streak"]["length"]) == (filled.time(1), filled.time(11), 0)
    assert (two["n_pieces"], two["n_defective_pieces"], two["n_boxes"]) == (5, 4, 5)
    assert two["main_defect_counts"][P] == 3 and two["current_streak"]["length"] == 3


def test_pieces_lists_the_main_defect_of_every_piece(filled):
    pieces = filled.queries.pieces()

    assert [p["piece_id"] for p in pieces] == [1, 3, 5, 6, 7, 11, 2, 4, 8, 9, 10]   # 按机台、时间
    third = pieces[1]
    assert (third["machine_seq"], third["main_defect"], third["main_confidence"], third["n_boxes"]) == (2, I, 0.85, 2)
    assert third["defect_classes"] == [I, S]


def test_query_outputs_are_json_ready(filled):
    q = filled.queries
    for output in (q.defect_counts(), q.machine_trend(1), q.recent_warnings(), q.list_records(), q.machine_summary()):
        json.dumps(output, allow_nan=False)


@pytest.mark.parametrize("call, message", [
    (lambda q: q.defect_counts(start="昨天"), "ISO 8601"),
    (lambda q: q.defect_counts(start="2026-12-28 09:00", end="2026-12-28 08:00"), "早于"),
    (lambda q: q.list_records(defect_class="裂纹"), "未知的缺陷类别"),
    (lambda q: q.defect_counts(machine_id=0), "机台编号"),
    (lambda q: q.machine_trend("三号"), "机台编号"),
    (lambda q: q.machine_trend(None), "machine_id"),
    (lambda q: q.machine_trend(1, bucket_size=0), "bucket_size"),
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


def attempt_writes(queries: QualityQueries) -> None:
    for sql in WRITES:
        with queries.engine.connect() as conn:
            with pytest.raises(DatabaseError):
                conn.execute(text(sql))
                conn.commit()


def test_query_layer_cannot_modify_or_delete_a_database_file(tmp_path, plant):
    db = tmp_path / "quality.db"
    fill(plant(db=db))
    digest = hashlib.sha256(db.read_bytes()).hexdigest()
    queries = QualityQueries.from_path(db)
    before = snapshot(queries)

    attempt_writes(queries)
    for name in QUERY_TOOLS:   # 调用全部查询工具
        getattr(queries, name)(1) if name == "machine_trend" else getattr(queries, name)()

    assert snapshot(queries) == before
    queries.close()
    assert hashlib.sha256(db.read_bytes()).hexdigest() == digest


def test_service_queries_on_the_in_memory_database_are_read_only(filled):
    before = snapshot(filled.queries)

    attempt_writes(filled.queries)

    assert snapshot(filled.queries) == before
    filled.produce((3, S))   # 服务自己的写连接不受影响
    assert filled.queries.defect_counts()["n_pieces"] == 12


def test_queries_refuse_a_writable_engine_and_a_missing_file(tmp_path):
    writable = SqliteDatabase(tmp_path / "w.db").writer_engine()
    with pytest.raises(ValueError, match="只读"):
        QualityQueries(writable)
    writable.dispose()

    with pytest.raises(FileNotFoundError, match="quality run"):
        QualityQueries.from_path(tmp_path / "missing.db")
    assert not (tmp_path / "missing.db").exists()


def test_query_layer_exposes_only_the_read_tools():
    public = {name for name in dir(QualityQueries) if not name.startswith("_") and callable(getattr(QualityQueries, name))}
    assert public == {*QUERY_TOOLS, "pieces", "from_path", "close"}
    with QualityService(ScriptedDetector()) as service:
        assert isinstance(service.queries, QualityQueries)
