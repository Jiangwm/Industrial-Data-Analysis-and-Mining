"""两个验收脚本（diagnosis_acceptance、quality_acceptance）共用的部分：每一步的检查记录、工具输出的读取、Markdown 对话
记录的写法、系统提示的记录（SHA-256 与全文，证明对话记录由哪一版提示产生），以及写出结果文件与打印汇总。"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import shutil

from idam.config import project_path, project_relative


@dataclass
class Check:
    description: str
    passed: bool
    detail: str = ""
    required: bool = True  # 不必需的检查只作记录（如大模型撰写的文字是否被采用）


@dataclass(kw_only=True)
class StepRecord:
    """验收的一步共有的部分：出错说明（如大模型调用失败）与检查项。两个验收脚本的 StepResult 都继承它。"""

    error: str | None = None
    checks: list[Check] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.error is None and all(c.passed for c in self.checks if c.required)

    def check(self, description: str, passed: bool, detail: str = "", required: bool = True) -> None:
        self.checks.append(Check(description, bool(passed), detail, required))


def last_output(turn, name: str) -> dict | None:
    """一轮问答（AgentTurn、QualityTurn）中工具 name 最后一次调用的输出（解析后的 JSON），没有调用时为 None。"""
    outputs = [json.loads(c.output) for c in turn.tool_calls if c.name == name]
    return outputs[-1] if outputs else None


# ---------- 系统提示 ----------


def prompt_records(prompts: Mapping[str, str]) -> list[dict]:
    """系统提示（名称 → 全文，如 {"idam.agents.quality_agent.SYSTEM_PROMPT_TEMPLATE": ...}）→ 名称、SHA-256 与全文。"""
    return [{"name": name, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "text": text}
            for name, text in prompts.items()]


def prompt_header_lines(records: Sequence[dict]) -> list[str]:
    """对话记录开头的系统提示行（名称与 SHA-256）。"""
    return [f"- 系统提示：`{r['name']}`，SHA-256 `{r['sha256']}`（全文见文末“系统提示”）" for r in records]


def prompt_appendix_lines(records: Sequence[dict]) -> list[str]:
    """对话记录末尾的系统提示全文（模板中的 {…} 在每次调用大模型前按当时的状态填入）。"""
    lines = ["", "## 系统提示", "", "模板中的 `{…}` 在每次调用大模型前按当时的状态填入。"]
    for r in records:
        lines += ["", f"<details><summary>{r['name']}（SHA-256 {r['sha256'][:12]}…）</summary>", "", "````text",
                  r["text"], "````", "", "</details>"]
    return lines


# ---------- Markdown ----------


def pretty_json(output: str) -> str:
    """工具输出（JSON 字符串）缩进后的文本；不是 JSON 时原样返回。"""
    try:
        return json.dumps(json.loads(output), ensure_ascii=False, indent=2)
    except ValueError:
        return output


def quote_lines(text: str) -> list[str]:
    """文字 → Markdown 引用块的各行。"""
    return [f"> {line}" if line.strip() else ">" for line in text.strip().splitlines()] or ["> （空）"]


def check_mark(check: Check) -> str:
    if check.passed:
        return "✅"
    return "❌" if check.required else "⚠️"


def check_lines(checks: Sequence[Check]) -> list[str]:
    """一步的检查项 → Markdown 列表。"""
    return [f"- {check_mark(c)} {c.description}" + (f"（{c.detail}）" if c.detail else "") for c in checks]


def tool_call_lines(calls) -> list[str]:
    """一轮的工具调用（ToolCallRecord 列表）→ Markdown：每次调用的名称与参数，输出折叠在 <details> 中。"""
    lines = ["**工具调用**", ""]
    if not calls:
        lines.append("（无）")
    for i, call in enumerate(calls, 1):
        lines += [
            f"{i}. `{call.name}({json.dumps(call.args, ensure_ascii=False)})`",
            "",
            "<details><summary>工具输出</summary>",
            "",
            "```json",
            pretty_json(call.output),
            "```",
            "",
            "</details>",
            "",
        ]
    return lines


# ---------- 输出 ----------


def save_and_print(steps: Sequence[StepRecord], n_llm_calls: int, name: str, markdown: str, data: dict,
                   out_dir: str | Path, copy_to: str | Path | None) -> int:
    """写出 <out_dir>/<name>.md 与 .json（copy_to 不为 None 时另复制 Markdown），打印每一步的结果与不通过的检查。

    返回退出码：全部步骤通过时为 0，否则为 1。
    """
    out = project_path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md_path, json_path = out / f"{name}.md", out / f"{name}.json"
    md_path.write_text(markdown, encoding="utf-8")
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    written = [md_path, json_path]
    if copy_to is not None:
        copy = project_path(copy_to)
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(md_path, copy)
        written.append(copy)

    for s in steps:
        print(f"步骤 {s.number} {'通过' if s.passed else '不通过'}：{s.title}" + (f"（{s.error}）" if s.error else ""))
        for c in s.checks:
            if not c.passed:
                print(f"    {'未通过' if c.required else '记录'}：{c.description}" + (f"（{c.detail}）" if c.detail else ""))
    print(f"大模型调用 {n_llm_calls} 次；已写入 " + "、".join(project_relative(p) for p in written))
    return 0 if all(s.passed for s in steps) else 1
