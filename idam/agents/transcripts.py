"""两个验收脚本（diagnosis_acceptance、quality_acceptance）共用的检查记录与 Markdown 对话记录的写法。"""

from dataclasses import dataclass
import json


@dataclass
class Check:
    description: str
    passed: bool
    detail: str = ""
    required: bool = True  # 不必需的检查只作记录（如大模型撰写的文字是否被采用）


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
