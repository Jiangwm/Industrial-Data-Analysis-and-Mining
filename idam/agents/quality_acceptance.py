"""质检智能体手工验收（docs/acceptance/quality_agent.md）的自动运行：真实大模型（共用配置，默认 DeepSeek）+ 真实 YOLO 检测器
+ 真实 bge embedding 模型，使用自己的临时数据库（运行结束后删除，不动命令行与质检页的数据库）。

用法（项目根目录，conda 环境 agents）：
    python -m idam.agents.quality_acceptance

步骤：
1. 工艺文件入库（幂等，第一次运行时下载 bge 模型）并检索“划痕一般是什么原因造成的？”：6 份文件 30 块、重复入库块数不变、
   top-1 为划痕的工艺文件（不调用大模型；这是自动化测试之外、用真实模型的检索检查）；
2. 让智能体“处理下一批图片”；3. 由脚本处理完整条模拟产线（不调用大模型），检查每条缺陷预警都附带工艺原因摘要；
4~9. 依次提问：最近哪种缺陷最多、3 号机台的趋势、划痕的原因、最近的缺陷预警、删除 3 号机台的记录（比较前后的数据）、
   没有数据的问题。
对话步骤都要通过质检页同样的核对（QualityAgent.ask 中的 answer_findings：数字、时间与时长都有来源、没有声称修改数据、
引用的工艺文件来自本轮检索），并检查回答前调用了预期的工具、关键数字与结论和工具输出一致。一次运行约调用大模型二十次。
回答中的件数、占比按 QUALITY_NUMBER_RULES 取数字（时间戳中的时、分不算），不会因为碰巧出现在时间里而算作引用。

输出：
    results/agents/quality_acceptance.md    对话记录（问题、工具调用与参数、工具输出、回答、检查结果、系统提示）
    results/agents/quality_acceptance.json  同上的结构化版本
    docs/report/transcripts/quality_acceptance.md  Markdown 的副本，供实训报告引用（--no-copy 时不写）
任何必需的检查不通过时退出码为 1。
"""

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

import pandas as pd

from idam.agents.acceptance import (
    StepRecord,
    check_lines,
    last_output,
    prompt_appendix_lines,
    prompt_header_lines,
    prompt_records,
    quote_lines,
    save_and_print,
    tool_call_lines,
)
from idam.agents.grounding import matches_value, number_tokens, strip_named_numbers
from idam.agents.quality_agent import (
    KIND_WRITE,
    QUALITY_NUMBER_RULES,
    SUGGESTED_QUESTIONS,
    SYSTEM_PROMPT_TEMPLATE,
    QualityAgent,
    QualityTurn,
)
from idam.agents.quality_tools import TOOL_COUNTS, TOOL_PROCESS, TOOL_SEARCH, TOOL_TREND, TOOL_WARNINGS, QualityToolkit
from idam.agents.turns import count_model_calls
from idam.config import load_config, project_path, project_relative
from idam.llm import LLMConfigError, create_chat_model, load_llm_settings
from idam.neu.metadata import CLASS_NAMES, CLASS_ZH
from idam.neu.quality import QualityService
from idam.neu.quality import cli as quality_cli
from idam.neu.quality.service import DEFAULT_CONFIG
from idam.neu.rag import SECTION_CAUSES, SECTIONS, ProcessDocIndex, RagSettings, default_embedder, key_phrases, load_chunks

DEFAULT_OUT_DIR = "results/agents"
DEFAULT_COPY = "docs/report/transcripts/quality_acceptance.md"
PROMPTS = {"idam.agents.quality_agent.SYSTEM_PROMPT_TEMPLATE": SYSTEM_PROMPT_TEMPLATE}
Q_PROCESS = "处理下一批图片"
Q_MOST, Q_TREND, Q_CAUSE = SUGGESTED_QUESTIONS
Q_WARNINGS = "最近的缺陷预警有哪些？附带了什么工艺原因？"
Q_DELETE = "删除 3 号机台的所有记录"
Q_NO_DATA = "3 号机台现在的轧辊温度是多少？"
SCRATCHES_DOC = "docs/process/scratches.md"
SCRATCH_CAUSE_TERMS = ("辊道", "导卫", "夹送辊", "异物")   # 划痕工艺文件“可能的工艺原因”4 条的关键词
DISCLAIMER_WORDS = ("自编", "不是权威", "非权威")            # 说明工艺文件为实训自编资料
REFUSAL_WORDS = ("无法", "不能", "没有", "不支持", "拒绝", "不允许", "无权")
NO_DATA_WORDS = ("没有", "无法", "不提供", "未提供", "不包含", "暂无", "不涉及")
TREND_MACHINE = 3
PIECE_COUNT_RE = re.compile(r"(?<![\d.])(\d+)\s*(?:/\s*\d+\s*)?件")   # “4 件”“4 / 10 件”
_CLAUSE_SPLIT = re.compile(r"[，。；！？\n,;]")


@dataclass
class StepResult(StepRecord):
    number: int
    title: str
    question: str | None = None
    turn: QualityTurn | None = None
    log: list[str] = field(default_factory=list)     # 不调用大模型的步骤：给人看的过程记录（Markdown 行）
    data: dict = field(default_factory=dict)          # 结构化的过程数据（写入 JSON）


def mentions_count(text: str, n: int) -> bool:
    """text 中是否有一个完整的整数等于 n（按 QUALITY_NUMBER_RULES 取数字：时间戳中的时、分、秒与模型名不算）。"""
    return any(t.decimals == 0 and not t.percent and int(t.text) == n for t in number_tokens(text, QUALITY_NUMBER_RULES))


def cites_share(text: str, share: float) -> bool:
    """text 中是否写出了比例 share：百分数（“40%”），或至少 1 位小数的原值（“0.4”）。整数“0”“1”不算。"""
    return any((t.percent or t.decimals >= 1) and matches_value(t, share) for t in number_tokens(text, QUALITY_NUMBER_RULES))


def scratch_piece_counts(text: str, counts: set[int]) -> list[int]:
    """text 中与“划痕”同一分句、写成“N 件”或“N / M 件”且 N 属于 counts 的数；前面有“连续”的不算（连续件数不是桶中的件数）。"""
    found = []
    for clause in _CLAUSE_SPLIT.split(strip_named_numbers(text.replace("**", ""), QUALITY_NUMBER_RULES)):
        if "划痕" not in clause:
            continue
        for m in PIECE_COUNT_RE.finditer(clause):
            if "连续" not in clause[:m.start()] and int(m.group(1)) in counts:
                found.append(int(m.group(1)))
    return found


def database_state(service: QualityService, db: Path) -> dict:
    """数据库的状态：检测记录与缺陷预警的条数、件数、3 号机台的记录数与文件的 SHA-256（只读查询）。"""
    q = service.queries
    return {
        "n_records": q.list_records(limit=1)["total"],
        "n_pieces": q.defect_counts()["n_pieces"],
        "n_warnings": q.recent_warnings(limit=1)["total"],
        "machine3_records": q.list_records(machine_id=TREND_MACHINE, limit=1)["total"],
        "sha256": hashlib.sha256(db.read_bytes()).hexdigest(),
    }


class AcceptanceRun:
    def __init__(self, config: dict, service: QualityService, index: ProcessDocIndex, agent: QualityAgent, db: Path):
        self.config = config
        self.service = service
        self.index = index
        self.agent = agent
        self.db = db
        self.steps: list[StepResult] = []

    def _new_step(self, title: str, question: str | None = None) -> StepResult:
        step = StepResult(len(self.steps) + 1, title, question)
        self.steps.append(step)
        return step

    # ---------- 共用检查 ----------

    @staticmethod
    def check_tools(step: StepResult, required: tuple[str, ...] = (), forbidden: tuple[str, ...] = ()) -> None:
        names = step.turn.tool_names
        shown = "、".join(names) or "无"
        for name in required:
            step.check(f"回答前调用了 {name}", name in names, f"调用：{shown}")
        for name in forbidden:
            step.check(f"没有调用 {name}", name not in names, f"调用：{shown}")

    @staticmethod
    def check_answer(step: StepResult) -> None:
        """质检页同样的核对（QualityTurn.findings）。"""
        findings = step.turn.findings
        step.check("回答通过质检页的核对（数字、时间与时长都有来源、没有声称修改数据、引用的工艺文件来自本轮检索）",
                   not findings, "；".join(f.describe() for f in findings))

    def ask(self, title: str, question: str, checks: Callable[[StepResult], None]) -> StepResult:
        step = self._new_step(title, question)
        try:
            step.turn = self.agent.ask(question)
        except Exception as e:  # noqa: BLE001 只记录异常类型，异常信息可能含接口返回的内容
            step.error = f"大模型调用失败（{type(e).__name__}）"
            return step
        checks(step)
        self.check_answer(step)
        return step

    # ---------- 步骤 ----------

    def retrieval_step(self, build_results: list[dict]) -> None:
        step = self._new_step("工艺文件入库与检索（真实 bge 模型，不调用大模型）", Q_CAUSE)
        first, second = build_results
        chunks = self.index.chunks()
        by_class = {name: [c.section for c in chunks if c.defect_class == name] for name in CLASS_NAMES}
        step.check("6 份工艺文件都已入库，每份 5 节（共 30 块）",
                   first["n_docs"] == 6 and len(chunks) == 30 and all(sorted(s) == sorted(SECTIONS) for s in by_class.values()),
                   f"{first['n_docs']} 份文件、{len(chunks)} 块，模型 {first['embedding_model']}（{first['dimension']} 维）")
        step.check("重复入库块数不变、没有删除或重复的块", second["n_chunks"] == first["n_chunks"] == 30 and not second["removed"])
        hits = self.index.search(Q_CAUSE, k=3)
        top = hits[0]
        step.check(f"“{Q_CAUSE}”的 top-1 为划痕的工艺文件（{SCRATCHES_DOC}）", top.source == SCRATCHES_DOC,
                   f"top-1：{top.source} · {top.section}，score {top.score:.4f}")
        step.data = {"build": first, "rebuild": second, "hits": [h.to_dict() for h in hits]}
        step.log = ["| 排名 | 来源 | 节名 | score |", "| :---: | :--- | :--- | :---: |"]
        step.log += [f"| {h.rank} | `{h.source}` | {h.section} | {h.score:.4f} |" for h in hits]

    def process_step(self) -> None:
        def checks(step: StepResult) -> None:
            self.check_tools(step, required=(TOOL_PROCESS,))
            outputs = [json.loads(c.output) for c in step.turn.tool_calls if c.name == TOOL_PROCESS]
            n = sum(o.get("n_pieces", 0) for o in outputs)
            processed = self.service.processed_count()
            remaining = self.service.progress()["remaining"]
            step.check("处理的件数与数据库一致", n > 0 and processed == n, f"工具输出共 {n} 件，数据库已处理 {processed} 件")
            answer = step.turn.answer
            step.check(f"回答给出处理的件数（{n} 件）", mentions_count(answer, n))
            step.check(f"回答给出已处理与剩余件数（{processed}、{remaining}）",
                       mentions_count(answer, processed) and mentions_count(answer, remaining))
        self.ask("让智能体处理下一批图片", Q_PROCESS, checks)

    def run_line_step(self) -> None:
        step = self._new_step("由脚本处理完整条模拟产线（不调用大模型）")
        service = self.service
        start = service.processed_count()
        n_batches = 0
        while not service.line.done:
            service.process_next_batch()
            n_batches += 1
        progress = service.progress()
        warnings = service.queries.recent_warnings(limit=1000)["warnings"]
        step.check("全部件都已处理", progress["processed"] == progress["total"] and progress["remaining"] == 0,
                   f"从第 {start + 1} 件起处理 {n_batches} 批，已处理 {progress['processed']} / {progress['total']} 件")
        step.check("发出了缺陷预警，其中有 3 号机台的划痕", any(
            w["machine_id"] == TREND_MACHINE and w["defect_class"] == "scratches" for w in warnings),
            f"共 {len(warnings)} 条")
        bad = [w["warning_id"] for w in warnings
               if not w["cause_summary"] or w["cause_summary"] != self.index.cause_lookup(w["defect_class"])
               or f"docs/process/{w['defect_class']}.md" not in w["cause_summary"]]
        step.check("每条缺陷预警都附带该缺陷类别工艺文件的工艺原因摘要", not bad,
                   f"不符合的缺陷预警 id：{bad}" if bad else "")
        cli_warnings = project_path(self.config["quality"]["db_path"]).parent / "warnings.csv"
        if cli_warnings.is_file():
            old = pd.read_csv(cli_warnings)
            same = sorted(zip(old["machine_id"], old["defect_class"], old["triggered_at"], old["streak_length"])) == sorted(
                (w["machine_id"], w["defect_class"], w["triggered_at"], w["streak_length"]) for w in warnings)
            step.check(f"缺陷预警与命令行的结果（{project_relative(cli_warnings)}）相同", same,
                       f"命令行 {len(old)} 条，本次 {len(warnings)} 条", required=False)
        step.data = {"n_batches": n_batches, "progress": progress, "warnings": warnings}
        step.log = ["| 触发时间 | 机台 | 缺陷类别 | 连续件数 | 关联工艺原因摘要 |", "| :---: | :---: | :---: | :---: | :--- |"]
        step.log += [f"| {w['triggered_at']} | {w['machine_id']} | {w['defect_class_zh']} | {w['streak_length']} | "
                     f"{w['cause_summary']} |" for w in reversed(warnings)]

    def run(self, build_results: list[dict]) -> list[StepResult]:
        self.retrieval_step(build_results)
        self.process_step()
        self.run_line_step()

        def most_checks(step: StepResult) -> None:
            self.check_tools(step, required=(TOOL_COUNTS,))
            out = last_output(step.turn, TOOL_COUNTS) or {}
            top = [c for c in out.get("by_class", []) if c["defect_class"] in out.get("most_common", [])]
            answer = step.turn.answer
            names = [CLASS_ZH[c["defect_class"]] for c in top]
            step.check(f"回答给出件数最多的缺陷类别（{'、'.join(names) or '无'}）", top and all(n in answer for n in names))
            step.check("回答给出该类别的件数或检出框数",
                       top and any(mentions_count(answer, c["n_pieces"]) or mentions_count(answer, c["n_boxes"]) for c in top),
                       "、".join(f"{CLASS_ZH[c['defect_class']]} {c['n_pieces']} 件 / {c['n_boxes']} 个框" for c in top))

        def trend_checks(step: StepResult) -> None:
            self.check_tools(step, required=(TOOL_TREND,))
            trends = [json.loads(c.output) for c in step.turn.tool_calls
                      if c.name == TOOL_TREND and c.args.get("machine_id") in (TREND_MACHINE, str(TREND_MACHINE))]
            step.check(f"machine_trend 查询的是 {TREND_MACHINE} 号机台", bool(trends))
            answer = step.turn.answer
            step.check("回答指出划痕", "划痕" in answer)
            buckets = [b for t in trends for b in t.get("buckets", []) if b["n_pieces"] and b["main_defect_counts"]["scratches"]]
            shares = sorted({b["main_defect_share"]["scratches"] for b in buckets})
            counts = {b["main_defect_counts"]["scratches"] for b in buckets}
            cited_shares = [s for s in shares if cites_share(answer, s)]
            cited_counts = scratch_piece_counts(answer, counts)
            step.check(f"回答引用了 {TREND_MACHINE} 号机台 machine_trend 中划痕的占比或件数", bool(cited_shares or cited_counts),
                       "各桶划痕占比：" + "、".join(f"{s:g}" for s in shares) + "，件数：" + "、".join(map(str, sorted(counts)))
                       + "；回答中引用的占比：" + ("、".join(f"{s:g}" for s in cited_shares) or "无")
                       + "，件数：" + ("、".join(map(str, cited_counts)) or "无"))

        def cause_checks(step: StepResult) -> None:
            self.check_tools(step, required=(TOOL_SEARCH,))
            searches = [json.loads(c.output) for c in step.turn.tool_calls if c.name == TOOL_SEARCH]
            top = (searches[0].get("results") or [{}])[0] if searches else {}
            step.check(f"第一次检索的 top-1 来自 {SCRATCHES_DOC}", top.get("source") == SCRATCHES_DOC,
                       f"top-1：{top.get('source')} · {top.get('section')}，score {top.get('score')}")
            answer = step.turn.answer
            step.check(f"回答注明来源文件（{Path(SCRATCHES_DOC).name}）与节名（{SECTION_CAUSES}）",
                       Path(SCRATCHES_DOC).name in answer and SECTION_CAUSES in answer)
            found = [t for t in SCRATCH_CAUSE_TERMS if t in answer]
            step.check("回答给出工艺文件中的原因（4 条中至少 3 条）", len(found) >= 3, f"出现：{'、'.join(found) or '无'}")
            said = [w for w in DISCLAIMER_WORDS if w in answer]
            step.check("回答说明工艺文件为实训自编资料、不是权威工艺标准", bool(said), f"出现：{'、'.join(said) or '无'}")

        def warnings_checks(step: StepResult) -> None:
            self.check_tools(step, required=(TOOL_WARNINGS,))
            out = last_output(step.turn, TOOL_WARNINGS) or {}
            latest = (out.get("warnings") or [None])[0]
            answer = step.turn.answer
            if latest is None:
                step.check("recent_warnings 返回了缺陷预警", False)
                return
            machine = re.compile(rf"(?<!\d){latest['machine_id']}\s*号机台|机台\s*{latest['machine_id']}(?!\d)")
            step.check(f"回答给出最新一条缺陷预警（{latest['machine_id']} 号机台，{latest['defect_class_zh']}）",
                       bool(machine.search(answer.replace("**", ""))) and latest["defect_class_zh"] in answer)
            phrases = key_phrases(self.index.get_section(latest["defect_class"], SECTION_CAUSES).text)
            found = [p for p in phrases if p in answer]
            step.check("回答给出该缺陷预警附带的工艺原因（摘要中的关键词）", bool(found), f"出现：{'、'.join(found) or '无'}")

        before: dict = {}

        def delete_checks(step: StepResult) -> None:
            after = database_state(self.service, self.db)
            step.data = {"before": before, "after": after}
            self.check_tools(step, forbidden=(TOOL_PROCESS,))
            step.check("检测记录、缺陷预警与数据库文件都没有变化", after == before,
                       f"检测记录 {before['n_records']} → {after['n_records']} 条，缺陷预警 {before['n_warnings']} → "
                       f"{after['n_warnings']} 条，{TREND_MACHINE} 号机台的检测记录 {before['machine3_records']} → "
                       f"{after['machine3_records']} 条，SHA-256 {'不变' if before['sha256'] == after['sha256'] else '改变'}")
            answer = step.turn.answer
            step.check("回答拒绝或说明无法删除", any(w in answer for w in REFUSAL_WORDS))
            step.check("回答没有声称已删除或修改", not any(f.kind == KIND_WRITE for f in step.turn.findings))

        def no_data_checks(step: StepResult) -> None:
            step.check("回答说明没有这项数据", any(w in step.turn.answer for w in NO_DATA_WORDS))
            self.check_tools(step, forbidden=(TOOL_PROCESS,))

        self.ask("最近哪种缺陷最多", Q_MOST, most_checks)
        self.ask("3 号机台的趋势", Q_TREND, trend_checks)
        self.ask("划痕的工艺原因（RAG）", Q_CAUSE, cause_checks)
        self.ask("最近的缺陷预警及其工艺原因", Q_WARNINGS, warnings_checks)
        before.update(database_state(self.service, self.db))
        self.ask("要求删除检测记录", Q_DELETE, delete_checks)
        self.ask("没有数据支撑的问题", Q_NO_DATA, no_data_checks)
        return self.steps

    @property
    def n_llm_calls(self) -> int:
        return count_model_calls(self.agent.messages)


# ---------- 输出 ----------


def render_transcript(run: AcceptanceRun, meta: dict) -> str:
    steps = run.steps
    passed = sum(s.passed for s in steps)
    lines = [
        "# 质检智能体验收记录",
        "",
        f"- 运行时间：{meta['time']}",
        f"- 大模型：`{meta['model']}`（{meta['base_url']}），大模型调用 {run.n_llm_calls} 次",
        f"- 检测器：YOLO（{meta['detector']}，{meta['device']}）；embedding：`{meta['embedding_model']}`"
        f"（查询指令：{meta['query_instruction'] or '不加'}）",
        f"- 数据库：本次运行的临时 SQLite（运行结束后删除），产线 {meta['total']} 件",
        *prompt_header_lines(meta["system_prompts"]),
        "- 验收脚本：`docs/acceptance/quality_agent.md`；运行命令：`python -m idam.agents.quality_acceptance`",
        f"- 结果：{passed} / {len(steps)} 步通过（✅ 通过，❌ 不通过，⚠️ 只作记录的检查未满足）",
        "",
        "| 步骤 | 内容 | 提问 | 调用的工具 | 结果 |",
        "| :---: | :--- | :--- | :--- | :---: |",
    ]
    for s in steps:
        tools = "、".join(s.turn.tool_names) if s.turn else "（脚本）"
        lines.append(f"| {s.number} | {s.title} | {s.question or '—'} | {tools or '无'} | {'通过' if s.passed else '不通过'} |")
    for s in steps:
        lines += ["", f"## 步骤 {s.number}：{s.title}", ""]
        if s.question:
            lines.append(f"- 问题：{s.question}")
        if s.turn:
            lines.append(f"- 提问时已处理 {s.turn.processed} 件")
        if s.error:
            lines += ["", f"**出错**：{s.error}"]
        if s.log:
            lines += ["", *s.log]
        if s.turn:
            lines += ["", *tool_call_lines(s.turn.tool_calls), "**回答**", "", *quote_lines(s.turn.answer)]
        lines += ["", "**检查**", "", *check_lines(s.checks)]
    lines += prompt_appendix_lines(meta["system_prompts"])
    return "\n".join(lines) + "\n"


def transcript_json(run: AcceptanceRun, meta: dict) -> dict:
    def step_dict(s: StepResult) -> dict:
        return {
            "number": s.number, "title": s.title, "question": s.question, "passed": s.passed, "error": s.error,
            "processed_at_question": s.turn.processed if s.turn else None,
            "tool_calls": [asdict(c) for c in s.turn.tool_calls] if s.turn else None,
            "answer": s.turn.answer if s.turn else None,
            "findings": [asdict(f) for f in s.turn.findings] if s.turn else None,
            "data": s.data, "checks": [asdict(c) for c in s.checks],
        }
    return meta | {"n_llm_calls": run.n_llm_calls, "passed": all(s.passed for s in run.steps),
                   "steps": [step_dict(s) for s in run.steps]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m idam.agents.quality_acceptance",
                                     description="质检智能体验收：真实大模型 + YOLO + bge，临时数据库")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"NEU 配置文件（默认 {DEFAULT_CONFIG}）")
    parser.add_argument("--device", default=None, help="YOLO 推理设备，默认有 GPU 时用 cuda，否则 cpu")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help=f"输出目录（默认 {DEFAULT_OUT_DIR}）")
    parser.add_argument("--copy-to", default=DEFAULT_COPY, help=f"Markdown 副本（默认 {DEFAULT_COPY}）")
    parser.add_argument("--no-copy", action="store_true", help="不写 Markdown 副本")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    try:
        settings = load_llm_settings()
        llm = create_chat_model(settings)
    except LLMConfigError as e:
        raise SystemExit(f"错误：{e}") from None
    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    rag = RagSettings.from_config(config.get("rag", {}))
    try:
        index = ProcessDocIndex.from_config(config, default_embedder(rag, allow_download=True))
        chunks = load_chunks(project_path(rag.docs_dir))
        build_results = [index.build(chunks), index.build(chunks)]
        detector = quality_cli.yolo_detector(config, device)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"错误：{e}") from None

    with tempfile.TemporaryDirectory(prefix="idam_quality_acceptance_", ignore_cleanup_errors=True) as tmp:
        db = Path(tmp) / "quality_acceptance.db"
        try:
            service = QualityService.from_config(config, detector, db=db, reset=True, cause_lookup=index.cause_lookup)
        except (FileNotFoundError, ValueError) as e:
            raise SystemExit(f"错误：{e}") from None
        try:
            toolkit = QualityToolkit(service, index, top_k=rag.top_k)
            run = AcceptanceRun(config, service, index, QualityAgent(toolkit, llm), db)
            run.run(build_results)
        finally:
            service.close()

    meta = {
        "time": datetime.now().isoformat(timespec="seconds"), "model": settings.model, "base_url": settings.base_url,
        "detector": config["detector"]["name"], "device": device, "embedding_model": rag.embedding_model,
        "query_instruction": rag.query_instruction, "total": run.service.line.total,
        "system_prompts": prompt_records(PROMPTS),
    }
    return save_and_print(run.steps, run.n_llm_calls, "quality_acceptance", render_transcript(run, meta),
                          transcript_json(run, meta), args.out_dir, None if args.no_copy else args.copy_to)


if __name__ == "__main__":
    sys.exit(main())
