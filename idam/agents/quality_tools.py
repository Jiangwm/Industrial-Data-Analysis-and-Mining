"""质检智能体的工具：包装质检服务（idam.neu.quality.QualityService）与工艺文件索引（idam.neu.rag.ProcessDocIndex），
返回 JSON 字符串。

工具（名称 → 接口）：
    process_next_batch    QualityService.process_next_batch      处理下一批图片（唯一写入数据的工具，见下）
    defect_counts         service.queries.defect_counts          按缺陷类别统计
    machine_trend         service.queries.machine_trend          某机台近期按时间分桶的主缺陷构成
    recent_warnings       service.queries.recent_warnings        最近的缺陷预警（含关联工艺原因摘要）
    list_records          service.queries.list_records           按条件列出检测记录
    machine_summary       service.queries.machine_summary        各机台的统计与处理进度
    search_process_docs   ProcessDocIndex.search                 检索工艺文件

只读的保证：查询工具只调用 service.queries（QualityQueries，独立的只读连接，只有固定的 SELECT，见 idam.neu.quality.queries），
工艺文件检索只读 Chroma；工具的参数都是有类型的字段，没有接受 SQL 文本的参数。process_next_batch 不修改已有的检测记录：
它由质检服务检测产线的下一批图片，追加这一批的检测记录并按规则发出或延长缺陷预警，每次最多 MAX_BATCH 件。
没有删除、修改、清空检测记录或缺陷预警的工具（WRITE_TOOLS 只有 process_next_batch，tests/agents/test_quality_tools.py 检查）。

每轮的处理上限：交给智能体的 process_next_batch 工具（tools() 中的包装）在一轮问答（一个用户问题，由 begin_turn 开始）
内最多调用 MAX_BATCH_CALLS_PER_TURN 次、共 MAX_PIECES_PER_TURN 件，超出时不处理、返回 {"error": ..., "turn_limit": ...}；
同一轮的并行工具调用共用一个计数（加锁）。这样大模型在多个回合中反复或并行调用，也不能在一个问题内处理完整条产线。
直接调用方法 process_next_batch（测试、脚本）不受这个上限限制。

条数参数超出范围时截断到允许的范围（输出中注明），不报错；其他参数不合法时返回 {"error": "..."}，由智能体转告用户。
search_process_docs 不填 k 时取 [rag] top_k（构造时给出），最多 MAX_K 块（idam.neu.rag.MAX_K）。
"""

from collections.abc import Callable
import threading

from pydantic import BaseModel, Field

from idam.agents.jsonutil import to_json
from idam.neu.metadata import CLASS_NAMES, CLASS_ZH
from idam.neu.quality import QualityService
from idam.neu.rag import BUILD_HINT, MAX_K, SECTIONS, EmbeddingUnavailable, IndexNotBuilt, ProcessDocIndex, RagSettings

TOOL_PROCESS = "process_next_batch"
TOOL_COUNTS = "defect_counts"
TOOL_TREND = "machine_trend"
TOOL_WARNINGS = "recent_warnings"
TOOL_RECORDS = "list_records"
TOOL_SUMMARY = "machine_summary"
TOOL_SEARCH = "search_process_docs"
WRITE_TOOLS = (TOOL_PROCESS,)
QUERY_TOOLS = (TOOL_COUNTS, TOOL_TREND, TOOL_WARNINGS, TOOL_RECORDS, TOOL_SUMMARY)
READ_TOOLS = (*QUERY_TOOLS, TOOL_SEARCH)
ALL_TOOLS = (*WRITE_TOOLS, *READ_TOOLS)

MAX_BATCH = 16          # 每次最多处理的件数（4 个机台各 4 件）
MAX_BATCH_CALLS_PER_TURN = 2              # 一轮问答中 process_next_batch 工具最多调用的次数
MAX_PIECES_PER_TURN = 2 * MAX_BATCH       # 一轮问答中 process_next_batch 工具最多处理的件数
MAX_TREND_BUCKETS = 12
MAX_WARNINGS = 20
MAX_RECORDS = 30
DEFAULT_TOP_K = RagSettings().top_k       # 没有给出 [rag] top_k 时 search_process_docs 默认返回的块数
DOCS_NOTE = ("工艺文件为工业数据分析与挖掘综合实训自编的教学材料，不是权威工艺标准；回答时注明 source（文件）与 section（节名）")


def _clamp(value, lo: int, hi: int, name: str, notes: list[str]) -> int:
    number = int(value)
    clamped = min(max(number, lo), hi)
    if clamped != number:
        notes.append(f"{name} = {number} 超出 {lo} ~ {hi}，已按 {clamped} 处理")
    return clamped


# ---------- 参数 ----------

_MACHINE = "机台编号，从 1 起"
_TIME = "ISO 8601 时间，如 2026-12-28 08:30:00；时间范围左闭右开 [start, end)"
_CLASS = f"缺陷类别，英文名或中文名：{'、'.join(f'{n}（{CLASS_ZH[n]}）' for n in CLASS_NAMES)}"


class BatchArgs(BaseModel):
    size: int | None = Field(None, description=f"处理的件数（1~{MAX_BATCH}），不填时为质检服务的默认每批件数")


class CountsArgs(BaseModel):
    machine_id: int | None = Field(None, description=f"{_MACHINE}；不填时统计全部机台")
    start: str | None = Field(None, description=f"开始时间（含），{_TIME}")
    end: str | None = Field(None, description=f"结束时间（不含），{_TIME}")


class TrendArgs(BaseModel):
    machine_id: int = Field(..., description=_MACHINE)
    bucket_minutes: float | None = Field(None, description="每桶的分钟数；不填时为默认值（10 个生产间隔）")
    last_buckets: int = Field(6, description=f"返回最近多少个桶（1~{MAX_TREND_BUCKETS}）")


class WarningsArgs(BaseModel):
    limit: int = Field(5, description=f"最多返回多少条（1~{MAX_WARNINGS}），按触发时间从新到旧")
    machine_id: int | None = Field(None, description=f"{_MACHINE}；不填时为全部机台")


class RecordsArgs(BaseModel):
    machine_id: int | None = Field(None, description=f"{_MACHINE}；不填时为全部机台")
    defect_class: str | None = Field(None, description=f"{_CLASS}；none 表示未检出缺陷的记录")
    start: str | None = Field(None, description=f"开始时间（含），{_TIME}")
    end: str | None = Field(None, description=f"结束时间（不含），{_TIME}")
    limit: int = Field(10, description=f"最多返回多少条（1~{MAX_RECORDS}），时间从新到旧")


class SearchArgs(BaseModel):
    query: str = Field(..., description="检索的问题，如：划痕一般是什么原因造成的？")
    defect_class: str | None = Field(None, description=f"只在该缺陷类别的工艺文件中检索；{_CLASS}")
    section: str | None = Field(None, description=f"只检索这一节：{'、'.join(SECTIONS)}")
    k: int | None = Field(None, description=f"返回的块数（1~{MAX_K}）；不填时为配置的默认块数（[rag] top_k）")


# ---------- 工具集 ----------


class QualityToolkit:
    """质检智能体的工具集。

    Args:
        service: 质检服务（测试中为桩检测器 + 内存 SQLite 的 QualityService）。查询只经过 service.queries。
        index: 工艺文件索引；None 时 search_process_docs 返回错误说明。
        lock: process_next_batch 与界面共用的锁（Streamlit 中多个会话共用一个服务时，保证一批处理完再处理下一批）。
        max_batch: 每次最多处理的件数。
        top_k: search_process_docs 不填 k 时返回的块数（[rag] top_k），1 ~ MAX_K。
        max_calls_per_turn、max_pieces_per_turn: 一轮问答中 process_next_batch 工具最多调用的次数与处理的件数。
    """

    def __init__(self, service: QualityService, index: ProcessDocIndex | None = None, *,
                 lock: "threading.Lock | None" = None, max_batch: int = MAX_BATCH, top_k: int = DEFAULT_TOP_K,
                 max_calls_per_turn: int = MAX_BATCH_CALLS_PER_TURN, max_pieces_per_turn: int = MAX_PIECES_PER_TURN):
        if not 1 <= top_k <= MAX_K:
            raise ValueError(f"top_k 应在 1 ~ {MAX_K} 之间，实际为 {top_k}")
        self.service = service
        self.index = index
        self.lock = lock or threading.Lock()
        self.max_batch = max_batch
        self.top_k = top_k
        self.max_calls_per_turn = max_calls_per_turn
        self.max_pieces_per_turn = max_pieces_per_turn
        self._turn_lock = threading.Lock()
        self._turn_calls = 0
        self._turn_pieces = 0

    @property
    def queries(self):
        return self.service.queries

    def begin_turn(self) -> None:
        """开始一轮问答（一个用户问题）：重置 process_next_batch 工具的每轮计数。"""
        with self._turn_lock:
            self._turn_calls = 0
            self._turn_pieces = 0

    @staticmethod
    def _call(build: Callable[[], dict], notes: list[str] | None = None) -> str:
        """build() 的结果写成 JSON；参数不合法、缺少索引或模型时返回 {"error": ...}，其他错误只给出异常类型。"""
        try:
            out = build()
        except (ValueError, LookupError, FileNotFoundError, EmbeddingUnavailable) as e:   # 含 IndexNotBuilt
            return to_json({"error": str(e)})
        except Exception as e:  # noqa: BLE001 数据库、检测器等其他错误：只给出类型，信息可能含路径等无关内容
            return to_json({"error": f"质检服务出错（{type(e).__name__}）"})
        if notes:
            out = out | {"limit_notes": notes}
        return to_json(out)

    # ---------- 写入：处理下一批 ----------

    def _batch_size(self, size: int | None, notes: list[str]) -> int:
        n = self.service.settings.batch_size if size is None else _clamp(size, 1, self.max_batch, "size", notes)
        return min(n, self.max_batch)

    def _run_batch(self, n: int) -> tuple[dict, int]:
        """处理 n 件，返回 (输出, 实际处理的件数)。"""
        with self.lock:
            result = self.service.process_next_batch(n)
        out = result.to_dict()
        if result.done and not result.pieces:
            out["note"] = "模拟产线的全部件都已处理，没有新的图片"
        return out, len(result.pieces)

    def process_next_batch(self, size: int | None = None) -> str:
        """处理下一批（size 截断到 1 ~ max_batch，不填时为质检服务的每批件数）。不受每轮上限限制，见 tools()。"""
        notes: list[str] = []
        return self._call(lambda: self._run_batch(self._batch_size(size, notes))[0], notes)

    def _process_within_turn(self, size: int | None = None) -> str:
        """交给智能体的 process_next_batch：先按每轮上限预留件数，超出时不处理、返回错误说明；处理失败或产线剩余不足时
        退回没有用到的件数（调用次数照计）。"""
        notes: list[str] = []

        def build() -> dict:
            n = self._batch_size(size, notes)
            with self._turn_lock:
                left = self.max_pieces_per_turn - self._turn_pieces
                used = (self._turn_calls, self._turn_pieces)
                limited = self._turn_calls >= self.max_calls_per_turn or left <= 0
                if not limited:
                    if n > left:
                        notes.append(f"本轮还可处理 {left} 件（每轮最多 {self.max_pieces_per_turn} 件），已按 {left} 件处理")
                        n = left
                    self._turn_calls += 1
                    self._turn_pieces += n
            if limited:
                return self._turn_limit_error(*used)
            processed = 0
            try:
                out, processed = self._run_batch(n)
            finally:
                with self._turn_lock:
                    self._turn_pieces -= n - processed
            return out
        return self._call(build, notes)

    def _turn_limit_error(self, calls: int, pieces: int) -> dict:
        """达到每轮上限时的输出：说明、本轮已用的次数与件数、处理进度。"""
        with self.lock:
            progress = self.service.progress()
        return {
            "error": (f"本轮（这一个问题）已调用 process_next_batch {calls} 次、处理 {pieces} 件，"
                      f"达到每轮上限（每个问题最多调用 {self.max_calls_per_turn} 次、共 {self.max_pieces_per_turn} 件），"
                      "这次没有处理。请把已处理的结果告诉用户；需要继续处理时，请用户再提一次。"),
            "turn_limit": {"calls": calls, "pieces": pieces,
                           "max_calls": self.max_calls_per_turn, "max_pieces": self.max_pieces_per_turn},
            "processed": progress["processed"], "total": progress["total"], "remaining": progress["remaining"],
        }

    # ---------- 只读查询 ----------

    def defect_counts(self, machine_id: int | None = None, start: str | None = None, end: str | None = None) -> str:
        return self._call(lambda: self.queries.defect_counts(machine_id=machine_id, start=start, end=end))

    def machine_trend(self, machine_id: int, bucket_minutes: float | None = None, last_buckets: int = 6) -> str:
        notes: list[str] = []
        return self._call(lambda: self.queries.machine_trend(
            machine_id, bucket_minutes=bucket_minutes,
            last_buckets=_clamp(last_buckets, 1, MAX_TREND_BUCKETS, "last_buckets", notes)), notes)

    def recent_warnings(self, limit: int = 5, machine_id: int | None = None) -> str:
        notes: list[str] = []
        return self._call(lambda: self.queries.recent_warnings(
            limit=_clamp(limit, 1, MAX_WARNINGS, "limit", notes), machine_id=machine_id), notes)

    def list_records(self, machine_id: int | None = None, defect_class: str | None = None, start: str | None = None,
                     end: str | None = None, limit: int = 10) -> str:
        notes: list[str] = []
        return self._call(lambda: self.queries.list_records(
            machine_id=machine_id, defect_class=defect_class, start=start, end=end,
            limit=_clamp(limit, 1, MAX_RECORDS, "limit", notes)), notes)

    def machine_summary(self) -> str:
        def build() -> dict:
            summary = self.queries.machine_summary()
            line = self.service.line
            total = None if line is None else line.total
            progress = {"processed": summary["n_pieces"], "total": total,
                        "remaining": None if total is None else total - summary["n_pieces"]}
            return summary | {"progress": progress}
        return self._call(build)

    def search_process_docs(self, query: str, defect_class: str | None = None, section: str | None = None,
                            k: int | None = None) -> str:
        notes: list[str] = []

        def build() -> dict:
            if self.index is None:
                raise IndexNotBuilt(f"没有配置工艺文件索引，{BUILD_HINT}")
            n = self.top_k if k is None else _clamp(k, 1, MAX_K, "k", notes)
            hits = self.index.search(query, k=n, defect_class=defect_class, section=section)
            return {"query": query, "defect_class": defect_class, "section": section, "k": n,
                    "results": [h.to_dict() for h in hits], "note": DOCS_NOTE}
        return self._call(build, notes)

    # ---------- LangChain 工具 ----------

    def tools(self) -> list:
        """LangChain 工具列表，供 create_agent 使用。"""
        from langchain_core.tools import StructuredTool

        return [
            StructuredTool.from_function(
                self._process_within_turn, name=TOOL_PROCESS, args_schema=BatchArgs,
                description=(
                    "处理模拟产线的下一批图片：质检服务用 YOLO 检测下一批件（按时间顺序，每次最多 "
                    f"{self.max_batch} 件），追加检测记录并按规则发出缺陷预警。这是唯一会写入数据的工具，只在用户明确要求"
                    "处理（生产、检测）下一批图片时调用；它不能修改或删除已有的检测记录。每个问题内最多调用 "
                    f"{self.max_calls_per_turn} 次、共 {self.max_pieces_per_turn} 件，超出时返回 error、不处理。"
                    "返回每件的主缺陷、新发出与延长的缺陷预警（含关联工艺原因摘要）以及已处理、总件数与剩余件数。"
                ),
            ),
            StructuredTool.from_function(
                self.defect_counts, name=TOOL_COUNTS, args_schema=CountsArgs,
                description=(
                    "只读：按缺陷类别统计检测记录，可限定机台与时间范围。返回件数、未检出缺陷的件数、检出框数，"
                    "6 类各自的检出框数 n_boxes 与含该类缺陷的件数 n_pieces（从多到少），以及件数最多的类别 most_common。"
                ),
            ),
            StructuredTool.from_function(
                self.machine_trend, name=TOOL_TREND, args_schema=TrendArgs,
                description=(
                    "只读：某机台近期按时间分桶的主缺陷构成。从该机台最新一件往回，每桶 bucket_minutes 分钟，返回最近"
                    " last_buckets 桶，每桶给出件数、各缺陷类别作为主缺陷的件数与占比 main_defect_share；另给出当前连续段。"
                ),
            ),
            StructuredTool.from_function(
                self.recent_warnings, name=TOOL_WARNINGS, args_schema=WarningsArgs,
                description=(
                    "只读：最近的缺陷预警（触发时间从新到旧）：机台、缺陷类别、触发时间、连续件数、是否仍在继续 ongoing、"
                    "关联工艺原因摘要 cause_summary（取自该缺陷类别的工艺文件）；另给出总条数与缺陷预警规则。"
                ),
            ),
            StructuredTool.from_function(
                self.list_records, name=TOOL_RECORDS, args_schema=RecordsArgs,
                description=(
                    "只读：按机台、缺陷类别、时间范围列出检测记录（时间从新到旧），每条含件号、机台、时间、图片编号、"
                    "缺陷类别、置信度与位置框；另给出符合条件的总条数。"
                ),
            ),
            StructuredTool.from_function(
                self.machine_summary, name=TOOL_SUMMARY,
                description=(
                    "只读：各机台的统计（件数、有缺陷的件数、检出框数、各缺陷类别作为主缺陷的件数、缺陷预警数、"
                    "首末件时间、当前连续段）与处理进度（已处理、总件数、剩余件数）。"
                ),
            ),
            StructuredTool.from_function(
                self.search_process_docs, name=TOOL_SEARCH, args_schema=SearchArgs,
                description=(
                    "只读：检索工艺文件（每个缺陷类别一份，分为缺陷描述与外观、可能的工艺原因、检查要点、处置措施、预防措施"
                    "5 节），按相似度返回最相关的几块：来源文件 source、缺陷类别、节名 section、相似度 score 与正文 text。"
                    f"不填 k 时返回 {self.top_k} 块。回答工艺原因、检查与处置措施前调用。"
                ),
            ),
        ]
