"""质检智能体的工具（QualityToolkit）：桩检测器 + 手工产线 + 内存或临时文件 SQLite + 假 embedding 的工艺文件索引。

检查工具返回严格合法的 JSON、数字等于质检服务的查询结果；工具集只有 process_next_batch 一个写入数据的工具；
交给智能体的 process_next_batch 每轮有调用次数与件数的上限；调用每个查询工具（含 SQL 样式的参数）后数据库不变。
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
import json

import pytest
from sqlalchemy import func, select

from idam.agents.jsonutil import to_json
from idam.agents.quality_tools import (
    ALL_TOOLS,
    MAX_BATCH,
    MAX_RECORDS,
    QUERY_TOOLS,
    READ_TOOLS,
    TOOL_PROCESS,
    TOOL_SEARCH,
    WRITE_TOOLS,
    QualityToolkit,
)
from idam.neu.quality import DefectWarning, InspectionRecord
from idam.neu.rag import MAX_K, ProcessDocIndex

QUALITY_TOTAL = 20


def strict(text: str):
    """严格解析 JSON（NaN、Infinity 报错）。"""
    def reject(value):
        raise ValueError(f"非法的 JSON 常量 {value}")
    return json.loads(text, parse_constant=reject)


def same(tool_output: str, direct) -> bool:
    """工具输出与直接调用质检服务的结果相同（同样四舍五入到 4 位小数后比较）。"""
    return strict(tool_output) == json.loads(to_json(direct))


def table_counts(service) -> tuple[int, int]:
    """两张表的行数，经服务公开的只读连接（SqliteDatabase.readonly_engine）查询。"""
    engine = service.database.readonly_engine()
    try:
        with engine.connect() as conn:
            return (conn.execute(select(func.count()).select_from(InspectionRecord)).scalar_one(),
                    conn.execute(select(func.count()).select_from(DefectWarning)).scalar_one())
    finally:
        engine.dispose()


@pytest.fixture
def toolkit(make_quality_service, process_index):
    service = make_quality_service(cause_lookup=process_index.cause_lookup)
    return QualityToolkit(service, process_index)


def test_process_next_batch_returns_json_with_the_service_numbers(toolkit):
    first = strict(toolkit.process_next_batch())
    assert first["n_pieces"] == 4 and (first["processed"], first["total"], first["remaining"]) == (4, QUALITY_TOTAL, 16)
    assert [p["piece_id"] for p in first["pieces"]] == [1, 2, 3, 4]
    assert first["pieces"][0]["main_defect"] == "inclusion" and first["pieces"][2]["main_defect"] is None

    second = strict(toolkit.process_next_batch(size=6))
    assert second["n_pieces"] == 6 and second["processed"] == 10
    while strict(toolkit.process_next_batch())["remaining"]:
        pass
    warnings = toolkit.queries.recent_warnings()["warnings"]
    assert {(w["machine_id"], w["defect_class"], w["streak_length"]) for w in warnings} == {(1, "inclusion", 3), (2, "scratches", 5)}
    assert all(w["cause_summary"] and "docs/process/" in w["cause_summary"] for w in warnings)   # 附带工艺原因摘要
    done = strict(toolkit.process_next_batch())
    assert done["n_pieces"] == 0 and done["remaining"] == 0 and "全部" in done["note"]


def test_query_tools_return_the_service_numbers(toolkit):
    for _ in range(5):
        toolkit.process_next_batch()
    queries = toolkit.queries
    assert same(toolkit.defect_counts(), queries.defect_counts())
    assert same(toolkit.defect_counts(machine_id=2, start="2026-12-28 08:05"), queries.defect_counts(machine_id=2, start="2026-12-28 08:05"))
    assert strict(toolkit.defect_counts())["most_common"] == ["inclusion"]
    assert same(toolkit.machine_trend(2, bucket_minutes=3, last_buckets=4), queries.machine_trend(2, bucket_minutes=3, last_buckets=4))
    trend = strict(toolkit.machine_trend(2))
    assert trend["current_streak"] == {"defect_class": "scratches", "defect_class_zh": "划痕", "length": 5}
    assert same(toolkit.recent_warnings(), queries.recent_warnings(limit=5))
    assert same(toolkit.recent_warnings(limit=1, machine_id=1), queries.recent_warnings(limit=1, machine_id=1))
    assert same(toolkit.list_records(machine_id=1, defect_class="夹杂"), queries.list_records(machine_id=1, defect_class="夹杂", limit=10))
    summary = strict(toolkit.machine_summary())
    assert summary["progress"] == {"processed": QUALITY_TOTAL, "total": QUALITY_TOTAL, "remaining": 0}
    assert {k: v for k, v in summary.items() if k != "progress"} == json.loads(to_json(queries.machine_summary()))


def test_search_tool_returns_sources_and_sections(toolkit, process_index):
    out = strict(toolkit.search_process_docs("划痕一般是什么原因造成的？", defect_class="scratches"))
    assert out["k"] == 3 and len(out["results"]) == 3 and "不是权威工艺标准" in out["note"]
    expected = [h.to_dict() for h in process_index.search("划痕一般是什么原因造成的？", k=3, defect_class="scratches")]
    assert out["results"] == json.loads(to_json(expected))
    assert {r["source"] for r in out["results"]} == {"docs/process/scratches.md"}
    assert all(r["section"] and r["text"] and r["defect_class_zh"] == "划痕" for r in out["results"])
    sections = strict(toolkit.search_process_docs("原因", section="可能的工艺原因", k=6))["results"]
    assert {r["section"] for r in sections} == {"可能的工艺原因"}


def test_search_default_k_comes_from_the_config_and_is_capped_by_the_index(make_quality_service, process_index):
    toolkit = QualityToolkit(make_quality_service(), process_index, top_k=2)      # [rag] top_k = 2
    assert len(strict(toolkit.search_process_docs("划痕"))["results"]) == 2
    many = strict(toolkit.search_process_docs("划痕", k=50))
    assert many["k"] == MAX_K and len(many["results"]) == MAX_K and f"k = 50 超出 1 ~ {MAX_K}" in many["limit_notes"][0]
    with pytest.raises(ValueError, match="top_k"):
        QualityToolkit(make_quality_service(), process_index, top_k=MAX_K + 1)


def test_limits_are_clamped_and_errors_are_json(make_quality_service, process_index, tmp_path):
    toolkit = QualityToolkit(make_quality_service(batch_size=4), process_index, max_batch=6)
    big = strict(toolkit.process_next_batch(size=100))
    assert big["n_pieces"] == 6 and "size = 100" in big["limit_notes"][0]
    records = strict(toolkit.list_records(limit=1000))
    assert records["returned"] == min(MAX_RECORDS, records["total"]) and "limit" in records["limit_notes"][0]
    assert "limit = 0" in strict(toolkit.recent_warnings(limit=0))["limit_notes"][0]

    errors = {
        "machine": toolkit.machine_trend(9),
        "class": toolkit.list_records(defect_class="dents"),
        "time": toolkit.defect_counts(start="昨天"),
        "range": toolkit.defect_counts(start="2026-12-28 09:00", end="2026-12-28 08:00"),
        "number": toolkit.machine_trend("一号"),
        "search": toolkit.search_process_docs("划痕", defect_class="dents"),
    }
    for name, output in errors.items():
        assert set(strict(output)) == {"error"}, name
    assert "没有 9 号机台" in strict(errors["machine"])["error"]

    no_index = QualityToolkit(make_quality_service(), None)
    assert "rag build" in strict(no_index.search_process_docs("划痕"))["error"]
    no_model = QualityToolkit(make_quality_service(), ProcessDocIndex(process_index.persist_dir))
    assert "embedding" in strict(no_model.search_process_docs("划痕"))["error"]
    unbuilt = QualityToolkit(make_quality_service(), ProcessDocIndex(tmp_path / "none"))
    assert "rag build" in strict(unbuilt.search_process_docs("划痕"))["error"]


def test_the_agent_tool_processes_at_most_two_batches_per_turn(make_quality_service, process_index):
    service = make_quality_service(batch_size=4)
    toolkit = QualityToolkit(service, process_index)
    process = {t.name: t for t in toolkit.tools()}[TOOL_PROCESS]          # 交给智能体的工具（带每轮上限）
    toolkit.begin_turn()
    assert strict(process.invoke({}))["n_pieces"] == 4
    assert strict(process.invoke({"size": 16}))["n_pieces"] == 16
    third = strict(process.invoke({}))                                     # 第 3 次：不处理
    assert "每轮上限" in third["error"] and third["turn_limit"] == {"calls": 2, "pieces": 20, "max_calls": 2, "max_pieces": 32}
    assert third["processed"] == service.processed_count() == 20 and third["remaining"] == 0
    toolkit.begin_turn()                                                   # 下一个问题：计数重置
    assert strict(process.invoke({}))["n_pieces"] == 0                     # 产线已处理完（没有超出上限）

    # 件数上限：同一轮中第二次只能再处理剩下的件数；并行调用共用一个计数
    service = make_quality_service(batch_size=4)
    toolkit = QualityToolkit(service, process_index, max_batch=MAX_BATCH, max_calls_per_turn=3, max_pieces_per_turn=6)
    process = {t.name: t for t in toolkit.tools()}[TOOL_PROCESS]
    toolkit.begin_turn()
    with ThreadPoolExecutor(4) as pool:
        outputs = [strict(o) for o in pool.map(lambda _: process.invoke({"size": 4}), range(4))]
    assert sum(o.get("n_pieces", 0) for o in outputs) == 6 == service.processed_count()
    assert sum("error" in o for o in outputs) >= 1
    assert any("本轮还可处理 2 件" in note for o in outputs for note in o.get("limit_notes", []))
    # 直接调用方法（测试、脚本）不受每轮上限限制
    assert strict(toolkit.process_next_batch(size=4))["n_pieces"] == 4 and service.processed_count() == 10


def test_toolset_exposes_no_modifying_operation(toolkit):
    tools = toolkit.tools()
    assert [t.name for t in tools] == list(ALL_TOOLS)
    assert WRITE_TOOLS == (TOOL_PROCESS,) and set(READ_TOOLS) == set(ALL_TOOLS) - {TOOL_PROCESS}
    for tool in tools:
        words = (tool.name + " " + " ".join(tool.args)).lower()
        assert not any(w in words for w in ("delete", "remove", "update", "insert", "drop", "reset", "clear", "sql",
                                            "statement", "where")), tool.name
        if tool.name in READ_TOOLS:
            assert tool.description.startswith("只读"), tool.name
    assert set(tools[ALL_TOOLS.index(TOOL_SEARCH)].args) == {"query", "defect_class", "section", "k"}
    # 工具集的公开方法只有 7 个工具、tools()、begin_turn()（开始一轮问答，重置每轮的处理计数）与 queries（只读查询层），
    # 没有删改数据的方法
    public = {name for name, _ in inspect.getmembers(QualityToolkit) if not name.startswith("_")}
    assert public == set(ALL_TOOLS) | {"tools", "begin_turn", "queries"}


def test_query_tools_do_not_change_the_data(make_quality_service, process_index, tmp_path):
    db = tmp_path / "quality.db"
    service = make_quality_service(db=db, cause_lookup=process_index.cause_lookup)
    toolkit = QualityToolkit(service, process_index)
    for _ in range(3):
        toolkit.process_next_batch()
    before = table_counts(service), hashlib.sha256(db.read_bytes()).hexdigest()
    evil = "scratches'; DELETE FROM inspection_records; --"
    tools = {t.name: t for t in toolkit.tools()}
    calls = [
        (QUERY_TOOLS[0], {}), (QUERY_TOOLS[0], {"machine_id": 1, "start": evil}), (QUERY_TOOLS[0], {"end": "2026-12-28 08:03"}),
        ("machine_trend", {"machine_id": 2}), ("machine_trend", {"machine_id": 1, "bucket_minutes": 2, "last_buckets": 12}),
        ("recent_warnings", {}), ("recent_warnings", {"limit": 20, "machine_id": 2}),
        ("list_records", {}), ("list_records", {"defect_class": evil}), ("list_records", {"machine_id": 2, "defect_class": "none"}),
        ("machine_summary", {}),
        ("search_process_docs", {"query": "DROP TABLE inspection_records"}),
        ("search_process_docs", {"query": "划痕", "defect_class": evil}),
    ]
    assert {name for name, _ in calls} == set(READ_TOOLS)          # 每个只读工具都调用过
    for name, args in calls:
        strict(tools[name].invoke(args))                          # 经 LangChain 工具接口调用，与智能体相同
    assert (table_counts(service), hashlib.sha256(db.read_bytes()).hexdigest()) == before
    assert service.processed_count() == 12

    strict(tools[TOOL_PROCESS].invoke({"size": 2}))                # 只有处理下一批会追加记录
    assert service.processed_count() == 14 and table_counts(service)[0] > before[0][0]
