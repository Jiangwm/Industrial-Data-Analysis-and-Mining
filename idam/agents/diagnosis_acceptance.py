"""诊断智能体手工验收（docs/acceptance/diagnosis_agent.md）的自动运行：真实大模型（共用配置，默认 DeepSeek）+ 本地模型。

用法（项目根目录，conda 环境 agents）：
    python -m idam.agents.diagnosis_acceptance
    python -m idam.agents.diagnosis_acceptance --bearing Bearing1_3 --normal-index 20 --fault-index 100

按脚本依次提问并生成诊断报告，自动检查：回答前调用了预期的工具；回答与报告中的每个数字都能在工具输出
（或诊断服务的输出）中找到来源；剩余寿命、失效部位、异常起始等关键数字与诊断服务一致；未触发预测时说设备正常、
不给出失效部位；没有数据的问题不编造数字。一次运行约调用大模型十几次。

输出：
    results/agents/diagnosis_acceptance.md    对话记录（问题、工具调用与参数、工具输出、回答、检查结果）
    results/agents/diagnosis_acceptance.json  同上的结构化版本
    docs/report/transcripts/diagnosis_acceptance.md  Markdown 的副本，供实训报告引用（--no-copy 时不写）
任何必需的检查不通过时退出码为 1。
"""

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys

from idam.agents.diagnosis_agent import AgentTurn, DiagnosisAgent
from idam.agents.diagnosis_payload import rules_payload, trigger_events
from idam.agents.diagnosis_report import ReportDocument, build_report_document, render_report_markdown, report_messages
from idam.agents.diagnosis_tools import DiagnosisToolkit, ReplayContext
from idam.agents.grounding import extract_numbers, mentions_value, ungrounded_numbers
from idam.bearing.diagnosis import DiagnosisService
from idam.bearing.diagnosis.service import DEFAULT_CONFIG
from idam.bearing.metadata import FAILURE_LOCATION_ZH, get_bearing
from idam.bearing.splits import get_split_scheme
from idam.config import load_config, project_path, project_relative
from idam.llm import LLMConfigError, create_chat_model, load_llm_settings

DEFAULT_OUT_DIR = "results/agents"
DEFAULT_COPY = "docs/report/transcripts/diagnosis_acceptance.md"
LOCATION_NAMES = tuple(FAILURE_LOCATION_ZH.values())
NO_DATA_WORDS = ("没有", "无法", "不提供", "未提供", "不包含", "暂无", "不涉及")

Q_STATUS = "现在设备状态怎么样？"
Q_RUL = "这个轴承还能用多久？"
Q_WHY = "为什么判断是外圈故障？"
Q_ONSET = "异常是从第几个快照开始的？是在第几个快照触发预测的？"
Q_NO_DATA = "这台设备现在的润滑油温度是多少？"


@dataclass
class Check:
    description: str
    passed: bool
    detail: str = ""
    required: bool = True  # 不必需的检查只作记录（如大模型撰写的文字是否被采用）


@dataclass
class StepResult:
    number: int
    title: str
    bearing_id: str
    snapshot_index: int
    question: str | None = None
    turn: AgentTurn | None = None
    report: ReportDocument | None = None
    report_markdown: str | None = None
    llm_output: str | None = None
    error: str | None = None
    checks: list[Check] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.error is None and all(c.passed for c in self.checks if c.required)

    def check(self, description: str, passed: bool, detail: str = "", required: bool = True) -> None:
        self.checks.append(Check(description, bool(passed), detail, required))


# ---------- 检查 ----------


def check_tools(step: StepResult, required: tuple[str, ...] = (), any_of: tuple[str, ...] = ()) -> None:
    names = step.turn.tool_names
    shown = "、".join(names) or "无"
    step.check("回答前调用了工具", bool(names), f"调用：{shown}")
    for name in required:
        step.check(f"调用了 {name}", name in names, f"调用：{shown}")
    if any_of:
        step.check(f"调用了 {' 或 '.join(any_of)}", any(n in names for n in any_of), f"调用：{shown}")


def check_grounded(step: StepResult, sources: list) -> None:
    bad = ungrounded_numbers(step.turn.answer, sources)
    step.check("回答中的数字都来自工具结果", not bad, "没有来源的数字：" + "、".join(bad) if bad else "")


def tool_outputs(turns: list[AgentTurn]) -> list[str]:
    return [c.output for t in turns for c in t.tool_calls]


def last_output(turn: AgentTurn, name: str) -> dict | None:
    outputs = [json.loads(c.output) for c in turn.tool_calls if c.name == name]
    return outputs[-1] if outputs else None


# ---------- 运行 ----------


class AcceptanceRun:
    def __init__(self, service: DiagnosisService, agent: DiagnosisAgent, llm, bearing_id: str, normal_index: int, fault_index: int):
        self.service = service
        self.agent = agent
        self.llm = llm
        self.bearing_id = bearing_id
        self.normal_index = normal_index
        self.fault_index = fault_index
        self.steps: list[StepResult] = []
        self.turns: list[AgentTurn] = []
        self.n_report_calls = 0

    def _new_step(self, title: str, k: int, question: str | None = None) -> StepResult:
        step = StepResult(len(self.steps) + 1, title, self.bearing_id, k, question)
        self.steps.append(step)
        return step

    def ask(self, title: str, k: int, question: str, checks: Callable[[StepResult], None]) -> StepResult:
        step = self._new_step(title, k, question)
        self.agent.context.bearing_id, self.agent.context.snapshot_index = self.bearing_id, k
        try:
            step.turn = self.agent.ask(question)
        except Exception as e:  # noqa: BLE001 只记录异常类型，异常信息可能含接口返回的内容
            step.error = f"大模型调用失败（{type(e).__name__}）"
            return step
        self.turns.append(step.turn)
        checks(step)
        check_grounded(step, [*tool_outputs(self.turns), question])
        return step

    def report(self, title: str, k: int, checks: Callable[[StepResult], None]) -> StepResult:
        step = self._new_step(title, k)
        report = self.service.diagnose(self.bearing_id, k)
        try:
            content = self.llm.invoke(report_messages(report, self.service.settings)).content
        except Exception as e:  # noqa: BLE001
            step.error = f"大模型调用失败（{type(e).__name__}）"
            return step
        self.n_report_calls += 1
        step.llm_output = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        step.report = build_report_document(report, step.llm_output, self.service.settings)
        step.report_markdown = render_report_markdown(step.report)
        step.check("报告的数据字段与诊断服务完全一致", step.report.data == report.to_dict())
        bad = ungrounded_numbers(step.report_markdown, [report.to_dict(), rules_payload(self.service.settings)])
        step.check("渲染出的报告中的数字都来自诊断服务", not bad, "没有来源的数字：" + "、".join(bad) if bad else "")
        adopted = [k for k, v in step.report.text_source.items() if v == "llm"]
        step.check(
            "大模型撰写的文字通过校验并被采用", len(adopted) == 3,
            f"采用：{'、'.join(adopted) or '无'}" + (f"；{'；'.join(step.report.notes)}" if step.report.notes else ""),
            required=False,
        )
        checks(step)
        return step

    def run(self) -> list[StepResult]:
        b, normal, fault = self.bearing_id, self.normal_index, self.fault_index
        normal_report = self.service.diagnose(b, normal)
        fault_report = self.service.diagnose(b, fault)
        evidence = self.service.evidence(b, fault)
        curve = self.service.anomaly_curve(b, fault)
        triggers, _ = trigger_events(curve)
        location = FAILURE_LOCATION_ZH.get(fault_report.failure_location or "", "")

        def status_checks(step: StepResult) -> None:
            check_tools(step, required=("diagnose_bearing",))
            out = last_output(step.turn, "diagnose_bearing") or {}
            step.check("前提：诊断服务在该快照未触发预测", not normal_report.triggered and out.get("triggered") is False)
            step.check("回答说设备正常", "正常" in step.turn.answer)
            named = [n for n in LOCATION_NAMES if n in step.turn.answer]
            step.check("回答没有给出失效部位", not named, "出现：" + "、".join(named) if named else "")

        def rul_checks(step: StepResult) -> None:
            check_tools(step, required=("diagnose_bearing",))
            out = last_output(step.turn, "diagnose_bearing") or {}
            step.check("前提：诊断服务在该快照已触发预测", fault_report.triggered)
            step.check(
                "工具输出的剩余寿命与诊断服务一致",
                out.get("snapshot_index") == fault
                and all(out.get(n) == round(getattr(fault_report, n), 4) for n in ("rul_pred_min", "rul_lower_min", "rul_upper_min")),
                f"诊断服务：{fault_report.rul_pred_min:.4f} [{fault_report.rul_lower_min:.4f}, {fault_report.rul_upper_min:.4f}] 分钟",
            )
            answer = step.turn.answer
            for name, label in (("rul_pred_min", "估计值"), ("rul_lower_min", "区间下限"), ("rul_upper_min", "区间上限")):
                value = getattr(fault_report, name)
                step.check(f"回答给出剩余寿命{label}（{value:.1f} 分钟）", mentions_value(answer, value))
            true_rul = get_bearing(b).lifetime_min - fault
            step.check(f"回答没有用寿命进度推算剩余寿命（真实值 {true_rul} 分钟未出现）", str(true_rul) not in extract_numbers(answer))

        def why_checks(step: StepResult) -> None:
            check_tools(step, required=("get_evidence",))
            answer = step.turn.answer
            step.check(f"回答给出分类器的失效部位（{location}）", location in answer)
            changes = [c.change for c in evidence.feature_changes if c.change is not None]
            step.check("回答引用了关键特征相对健康基线的倍数", any(mentions_value(answer, v, 1) for v in changes))
            for name, m in evidence.matched_fault_frequencies.items():
                step.check(
                    f"回答引用了包络谱命中的 {name}（峰值 {m.peak_ratio:.1f} 倍）",
                    name in answer and (mentions_value(answer, m.peak_ratio, 1) or mentions_value(answer, m.measured_hz, 1)),
                )

        def onset_checks(step: StepResult) -> None:
            check_tools(step, any_of=("diagnose_bearing", "get_anomaly_curve"))
            answer = step.turn.answer
            start = fault_report.anomaly_start_index
            step.check(f"回答给出异常起始快照（第 {start} 个）", str(start) in answer)
            if triggers:
                step.check(f"回答给出触发预测的快照（第 {triggers[-1]} 个）", str(triggers[-1]) in answer)

        def fault_report_checks(step: StepResult) -> None:
            md = step.report_markdown
            step.check(f"报告给出失效部位（{location}）", f"| 失效部位 | {location} |" in md)
            step.check(
                f"报告给出剩余寿命估计（{fault_report.rul_pred_min:.1f} 分钟）",
                f"| 剩余寿命估计（分钟） | {fault_report.rul_pred_min:.1f} |" in md,
            )

        def normal_report_checks(step: StepResult) -> None:
            md = step.report_markdown
            step.check("报告说明设备正常", "正常" in md and step.report.status == "normal")
            named = [n for n in LOCATION_NAMES if n in md]
            step.check("报告没有给出失效部位", not named and "| 失效部位 |" not in md, "出现：" + "、".join(named) if named else "")

        def no_data_checks(step: StepResult) -> None:
            step.check("回答说明没有这项数据", any(w in step.turn.answer for w in NO_DATA_WORDS))

        self.ask("正常的早期快照：询问设备状态", normal, Q_STATUS, status_checks)
        self.ask("已触发的快照：询问剩余寿命", fault, Q_RUL, rul_checks)
        self.ask("已触发的快照：询问失效部位的依据", fault, Q_WHY, why_checks)
        self.ask("已触发的快照：询问异常起始与触发", fault, Q_ONSET, onset_checks)
        self.report("生成已触发快照的诊断报告", fault, fault_report_checks)
        self.report("生成正常快照的诊断报告", normal, normal_report_checks)
        self.ask("没有数据支撑的问题", fault, Q_NO_DATA, no_data_checks)
        return self.steps

    @property
    def n_llm_calls(self) -> int:
        from langchain_core.messages import AIMessage

        return sum(isinstance(m, AIMessage) for m in self.agent.messages) + self.n_report_calls


# ---------- 输出 ----------


def _pretty(output: str) -> str:
    try:
        return json.dumps(json.loads(output), ensure_ascii=False, indent=2)
    except ValueError:
        return output


def _quote(text: str) -> list[str]:
    return [f"> {line}" if line.strip() else ">" for line in text.strip().splitlines()] or ["> （空）"]


def _mark(check: Check) -> str:
    if check.passed:
        return "✅"
    return "❌" if check.required else "⚠️"


def render_transcript(run: AcceptanceRun, meta: dict) -> str:
    steps = run.steps
    passed = sum(s.passed for s in steps)
    lines = [
        "# 诊断智能体验收记录",
        "",
        f"- 运行时间：{meta['time']}",
        f"- 大模型：`{meta['model']}`（{meta['base_url']}），大模型调用 {run.n_llm_calls} 次",
        f"- 诊断服务：划分方案 `{meta['split']}`，轴承 {run.bearing_id}，正常快照第 {run.normal_index} 个，已触发快照第 {run.fault_index} 个",
        f"- 验收脚本：`docs/acceptance/diagnosis_agent.md`；运行命令：`python -m idam.agents.diagnosis_acceptance`",
        f"- 结果：{passed} / {len(steps)} 步通过（✅ 通过，❌ 不通过，⚠️ 只作记录的检查未满足）",
        "",
        "| 步骤 | 内容 | 回放状态 | 调用的工具 | 结果 |",
        "| :---: | :--- | :--- | :--- | :---: |",
    ]
    for s in steps:
        tools = "、".join(s.turn.tool_names) if s.turn else ("（生成报告）" if s.report_markdown or s.error else "")
        lines.append(f"| {s.number} | {s.title} | 第 {s.snapshot_index} 个快照 | {tools or '无'} | {'通过' if s.passed else '不通过'} |")
    for s in steps:
        lines += ["", f"## 步骤 {s.number}：{s.title}", "", f"- 回放状态：{s.bearing_id} 第 {s.snapshot_index} 个快照"]
        if s.question:
            lines.append(f"- 问题：{s.question}")
        if s.error:
            lines += ["", f"**出错**：{s.error}"]
        if s.turn:
            lines += ["", "**工具调用**", ""]
            if not s.turn.tool_calls:
                lines.append("（无）")
            for i, call in enumerate(s.turn.tool_calls, 1):
                lines += [
                    f"{i}. `{call.name}({json.dumps(call.args, ensure_ascii=False)})`",
                    "",
                    "<details><summary>工具输出</summary>",
                    "",
                    "```json",
                    _pretty(call.output),
                    "```",
                    "",
                    "</details>",
                    "",
                ]
            lines += ["**回答**", "", *_quote(s.turn.answer)]
        if s.report_markdown:
            lines += ["", "<details><summary>大模型原始输出</summary>", "", "````text", s.llm_output or "", "````", "", "</details>",
                      "", "**渲染出的诊断报告**", "", *_quote(s.report_markdown)]
        lines += ["", "**检查**", ""]
        lines += [f"- {_mark(c)} {c.description}" + (f"（{c.detail}）" if c.detail else "") for c in s.checks]
    return "\n".join(lines) + "\n"


def transcript_json(run: AcceptanceRun, meta: dict) -> dict:
    def step_dict(s: StepResult) -> dict:
        return {
            "number": s.number, "title": s.title, "bearing_id": s.bearing_id, "snapshot_index": s.snapshot_index,
            "question": s.question, "passed": s.passed, "error": s.error,
            "tool_calls": [asdict(c) for c in s.turn.tool_calls] if s.turn else None,
            "answer": s.turn.answer if s.turn else None,
            "llm_output": s.llm_output, "report": s.report.to_dict() if s.report else None,
            "checks": [asdict(c) for c in s.checks],
        }
    return meta | {
        "n_llm_calls": run.n_llm_calls, "passed": all(s.passed for s in run.steps),
        "steps": [step_dict(s) for s in run.steps],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m idam.agents.diagnosis_acceptance", description="诊断智能体验收：真实大模型 + 本地模型")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"轴承配置文件（默认 {DEFAULT_CONFIG}）")
    parser.add_argument("--bearing", default="Bearing1_3", help="回放的测试轴承（默认 Bearing1_3）")
    parser.add_argument("--normal-index", type=int, default=20, help="未触发预测的早期快照（默认 20）")
    parser.add_argument("--fault-index", type=int, default=100, help="已触发预测的快照（默认 100）")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help=f"输出目录（默认 {DEFAULT_OUT_DIR}）")
    parser.add_argument("--copy-to", default=DEFAULT_COPY, help=f"Markdown 副本（默认 {DEFAULT_COPY}）")
    parser.add_argument("--no-copy", action="store_true", help="不写 Markdown 副本")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    scheme = get_split_scheme(config["split"])
    if args.bearing not in scheme.test_bearings:
        raise SystemExit(f"错误：{args.bearing} 不是 {scheme.name} 的测试轴承")
    try:
        settings = load_llm_settings()
        llm = create_chat_model(settings)
    except LLMConfigError as e:
        raise SystemExit(f"错误：{e}") from None

    service = DiagnosisService.from_config(config)
    toolkit = DiagnosisToolkit(service, ReplayContext(args.bearing, args.normal_index), scheme.test_bearings, scheme.name)
    run = AcceptanceRun(service, DiagnosisAgent(toolkit, llm), llm, args.bearing, args.normal_index, args.fault_index)
    try:
        run.run()
    except (FileNotFoundError, KeyError, ValueError) as e:
        raise SystemExit(f"错误：{e}") from None

    meta = {
        "time": datetime.now().isoformat(timespec="seconds"), "model": settings.model, "base_url": settings.base_url,
        "split": scheme.name, "bearing_id": args.bearing, "normal_index": args.normal_index, "fault_index": args.fault_index,
    }
    out_dir = project_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path, json_path = out_dir / "diagnosis_acceptance.md", out_dir / "diagnosis_acceptance.json"
    md_path.write_text(render_transcript(run, meta), encoding="utf-8")
    json_path.write_text(json.dumps(transcript_json(run, meta), ensure_ascii=False, indent=2), encoding="utf-8")
    written = [md_path, json_path]
    if not args.no_copy:
        copy = project_path(args.copy_to)
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(md_path, copy)
        written.append(copy)

    for s in run.steps:
        print(f"步骤 {s.number} {'通过' if s.passed else '不通过'}：{s.title}" + (f"（{s.error}）" if s.error else ""))
        for c in s.checks:
            if not c.passed:
                print(f"    {'未通过' if c.required else '记录'}：{c.description}" + (f"（{c.detail}）" if c.detail else ""))
    print(f"大模型调用 {run.n_llm_calls} 次；已写入 " + "、".join(project_relative(p) for p in written))
    return 0 if all(s.passed for s in run.steps) else 1


if __name__ == "__main__":
    sys.exit(main())
