"""实训报告的一致性检查：引用的图片是否存在、图片目录中没有被引用的图、图表编号的重复与缺号。

用法（在项目根目录）：
    conda run -n agents python -m idam.report_check                          # 检查 docs/report/实训报告.md
    conda run -n agents python -m idam.report_check 报告.md --figures 图片目录

检查内容（代码块与行内代码中的内容不算）：
    - 图片：每个 ![](路径) 引用的文件都存在，且在图片目录（默认 docs/report/figures/）下；
    - 未引用的图：图片目录中没有被报告引用的图片文件；
    - 编号：【图 x-y】【表 x-y】（可带字母后缀，如【表 4-1a】）在同一章内不重复、不缺号、按顺序出现，
      字母后缀从 a 起连续；
    - 引用：正文中的“图 x-y”“表 x-y”都有对应的【图 x-y】【表 x-y】。
发现问题时退出码为 1。
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import re
import sys

from idam.config import project_path

DEFAULT_REPORT = "docs/report/实训报告.md"  # 相对项目根目录
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp")

_FENCE = re.compile(r"^(```|~~~).*?^\1[^\n]*$", re.M | re.S)
_INLINE_CODE = re.compile(r"`+[^`\n]*`+")
_IMAGE = re.compile(r"!\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
_LABEL = re.compile(r"【\s*(图|表)\s*(\d+)-(\d+)([a-z]?)\s*】")
_REFERENCE = re.compile(r"(?<!【)(?<!【 )(图|表)\s?(\d+)-(\d+)([a-z]?)(?![\d】])")


@dataclass(frozen=True, order=True)
class Label:
    """一个图表编号，如【表 4-1a】为 Label("表", 4, 1, "a")。"""

    kind: str
    chapter: int
    number: int
    suffix: str = ""

    def __str__(self) -> str:
        return f"{self.kind} {self.chapter}-{self.number}{self.suffix}"


@dataclass
class ReportCheck:
    """一份报告的检查结果；各列表为空时没有问题。"""

    images: list[str] = field(default_factory=list)  # 引用的图片（按出现顺序，去重）
    missing_images: list[str] = field(default_factory=list)  # 文件不存在
    outside_figures: list[str] = field(default_factory=list)  # 文件存在，但不在图片目录下
    unreferenced_figures: list[str] = field(default_factory=list)  # 图片目录中没有被引用的图
    labels: list[Label] = field(default_factory=list)  # 【图 x-y】【表 x-y】，按出现顺序
    duplicate_labels: list[Label] = field(default_factory=list)
    numbering_gaps: list[str] = field(default_factory=list)  # 缺号的说明，如“表 4-2 缺号（同章已有表 4-3）”
    out_of_order: list[str] = field(default_factory=list)
    dangling_references: list[str] = field(default_factory=list)  # 正文引用了没有定义的编号

    @property
    def ok(self) -> bool:
        return not (self.missing_images or self.outside_figures or self.unreferenced_figures
                    or self.duplicate_labels or self.numbering_gaps or self.out_of_order
                    or self.dangling_references)


def strip_code(text: str) -> str:
    """去掉围栏代码块与行内代码，其中的图片语法与编号不算（如写作说明中的示例 `![](…)`）。"""
    text = _FENCE.sub("", text)
    return _INLINE_CODE.sub("", text)


def image_references(text: str) -> list[str]:
    """报告中引用的图片路径，按出现顺序、去重（代码中的不算）。"""
    return list(dict.fromkeys(m.group(1) for m in _IMAGE.finditer(strip_code(text))))


def _labels(pattern: re.Pattern, text: str) -> list[Label]:
    return [Label(m.group(1), int(m.group(2)), int(m.group(3)), m.group(4))
            for m in pattern.finditer(strip_code(text))]


def figure_labels(text: str) -> list[Label]:
    """报告中的【图 x-y】【表 x-y】编号，按出现顺序（代码中的不算）。"""
    return _labels(_LABEL, text)


def label_references(text: str) -> list[Label]:
    """正文中不带【】的“图 x-y”“表 x-y”引用（代码中的不算）。"""
    return _labels(_REFERENCE, text)


def numbering_issues(labels: list[Label]) -> tuple[list[Label], list[str], list[str]]:
    """编号的重复、缺号与顺序问题。

    同一章的图（或表）的主编号应为 1、2、3……不缺号，字母后缀从 a 起连续；第一次出现的顺序应与编号顺序一致。
    """
    seen: set[Label] = set()
    duplicates: list[Label] = []
    for label in labels:
        if label in seen and label not in duplicates:
            duplicates.append(label)
        seen.add(label)

    gaps: list[str] = []
    groups: dict[tuple[str, int], set[Label]] = defaultdict(set)
    for label in seen:
        groups[(label.kind, label.chapter)].add(label)
    for (kind, chapter), group in sorted(groups.items()):
        numbers = sorted({lb.number for lb in group})
        for n in range(1, numbers[-1] + 1):
            if n not in numbers:
                later = next(m for m in numbers if m > n)
                gaps.append(f"{kind} {chapter}-{n} 缺号（同章已有 {kind} {chapter}-{later}）")
        for n in numbers:
            suffixes = {lb.suffix for lb in group if lb.number == n and lb.suffix}
            if not suffixes:
                continue
            expected = {chr(c) for c in range(ord("a"), ord(max(suffixes)) + 1)}
            missing = sorted(expected - suffixes)
            if missing:
                gaps.append(f"{kind} {chapter}-{n} 的字母后缀缺少 " + "、".join(f"{kind} {chapter}-{n}{s}" for s in missing))

    out_of_order: list[str] = []
    last: dict[tuple[str, int], Label] = {}
    first_seen: set[Label] = set()
    for label in labels:
        if label in first_seen:
            continue
        first_seen.add(label)
        key = (label.kind, label.chapter)
        previous = last.get(key)
        if previous is not None and label < previous:
            out_of_order.append(f"{label} 出现在 {previous} 之后")
        else:
            last[key] = label
    return duplicates, gaps, out_of_order


def check_report(report: str | Path, figures_dir: str | Path | None = None) -> ReportCheck:
    """检查一份 Markdown 报告；图片路径按报告所在目录解析，图片目录默认为报告旁的 figures/。"""
    report = Path(report)
    figures_dir = Path(figures_dir) if figures_dir is not None else report.parent / "figures"
    text = report.read_text(encoding="utf-8")
    result = ReportCheck(images=image_references(text), labels=figure_labels(text))

    figures_root = figures_dir.resolve()
    referenced: set[Path] = set()
    for ref in result.images:
        path = (report.parent / ref).resolve()
        if not path.is_file():
            result.missing_images.append(ref)
            continue
        referenced.add(path)
        if not path.is_relative_to(figures_root):
            result.outside_figures.append(ref)
    if figures_dir.is_dir():
        for path in sorted(figures_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and path.resolve() not in referenced:
                result.unreferenced_figures.append(path.relative_to(figures_dir).as_posix())

    result.duplicate_labels, result.numbering_gaps, result.out_of_order = numbering_issues(result.labels)
    defined = set(result.labels)
    result.dangling_references = list(dict.fromkeys(
        str(ref) for ref in label_references(text) if ref not in defined))
    return result


def format_check(result: ReportCheck) -> str:
    """检查结果的中文摘要，每类问题一段。"""
    n_figures = sum(1 for lb in set(result.labels) if lb.kind == "图")
    n_tables = sum(1 for lb in set(result.labels) if lb.kind == "表")
    lines = [f"引用的图片：{len(result.images)} 张；图表编号：图 {n_figures} 个、表 {n_tables} 个"]
    sections = [
        ("图片文件不存在", result.missing_images),
        ("图片不在图片目录下", result.outside_figures),
        ("图片目录中没有被引用的图", result.unreferenced_figures),
        ("重复的编号", [str(lb) for lb in result.duplicate_labels]),
        ("缺号", result.numbering_gaps),
        ("编号顺序", result.out_of_order),
        ("引用了没有定义的编号", result.dangling_references),
    ]
    for title, items in sections:
        lines.append(f"{title}：" + ("无" if not items else f"{len(items)} 项"))
        lines.extend(f"  - {item}" for item in items)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="检查实训报告的图片引用与图表编号")
    parser.add_argument("report", nargs="?", default=DEFAULT_REPORT,
                        help=f"报告路径（默认 {DEFAULT_REPORT}，相对路径按项目根目录解析）")
    parser.add_argument("--figures", default=None, help="图片目录（默认为报告旁的 figures/）")
    args = parser.parse_args(argv)
    figures = project_path(args.figures) if args.figures is not None else None
    result = check_report(project_path(args.report), figures)
    print(format_check(result))
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
