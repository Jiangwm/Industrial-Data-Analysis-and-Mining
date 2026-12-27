"""工艺文件的读取与分块：docs/process/ 下每个缺陷类别一份 Markdown，按二级标题（## ）切成块。

一份工艺文件的格式：
    ---
    defect_class: scratches          # 缺陷类别英文名（idam.neu.metadata.CLASS_NAMES）
    defect_class_zh: 划痕            # 中文名，须与 CLASS_ZH 一致
    ---
    # 划痕工艺文件                    # 标题
    > 说明……                         # 标题与第一个二级标题之间的内容不入库
    ## 缺陷描述与外观
    ## 可能的工艺原因                 # 列表项写成“- **关键词**：说明”，关联工艺原因摘要取其中的关键词
    ## 检查要点
    ## 处置措施
    ## 预防措施

每份文件必须恰好有 SECTIONS 中的 5 节（顺序不限，不能重复）；目录中 6 个缺陷类别必须各有一份。不符合时报 ValueError，
入库前就发现问题，而不是检索时才缺内容。

一块（Chunk）为一节：块 id 为“缺陷类别#节序号”（如 scratches#1），由文件内容决定，重复入库时 id 相同（见 store.build）。
送去 embedding 的文本为“标题：节名”一行加正文，让短问题（“划痕的原因”）也能匹配到类别与节名；存储与返回的 text 只有正文。
"""

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
import re

from idam.config import project_relative
from idam.neu.metadata import CLASS_NAMES, CLASS_ZH

SECTION_DESCRIPTION = "缺陷描述与外观"
SECTION_CAUSES = "可能的工艺原因"
SECTION_CHECKS = "检查要点"
SECTION_ACTIONS = "处置措施"
SECTION_PREVENTION = "预防措施"
SECTIONS = (SECTION_DESCRIPTION, SECTION_CAUSES, SECTION_CHECKS, SECTION_ACTIONS, SECTION_PREVENTION)

_FRONT_MATTER_RE = re.compile(r"\A---[ \t]*\n(?P<body>.*?)\n---[ \t]*\n", re.S)
_KEY_PHRASE_RE = re.compile(r"(?m)^[ \t]*[-*+][ \t]+\*\*(?P<phrase>[^*]+)\*\*")


@dataclass(frozen=True)
class Section:
    name: str
    text: str     # 正文（去掉首尾空白）


@dataclass(frozen=True)
class ProcessDoc:
    """一份工艺文件。source 为相对项目根目录的 POSIX 路径（项目外的文件为原路径）。"""

    source: str
    defect_class: str
    title: str
    sections: tuple[Section, ...]

    @property
    def defect_class_zh(self) -> str:
        return CLASS_ZH[self.defect_class]

    def section(self, name: str) -> Section:
        for section in self.sections:
            if section.name == name:
                return section
        raise KeyError(f"{self.source} 中没有“{name}”一节")


@dataclass(frozen=True)
class Chunk:
    """入库的一块：一份工艺文件的一节。"""

    chunk_id: str
    source: str
    defect_class: str
    title: str
    section: str
    section_index: int    # 该节在文件中的序号，从 0 起
    text: str

    @property
    def defect_class_zh(self) -> str:
        return CLASS_ZH[self.defect_class]

    @property
    def embedding_text(self) -> str:
        """送去 embedding 的文本：“标题：节名”一行 + 正文。"""
        return f"{self.title}：{self.section}\n{self.text}"

    def metadata(self) -> dict:
        """存入 Chroma 的元数据（值只能是 str / int / float / bool）。"""
        return {"source": self.source, "defect_class": self.defect_class, "defect_class_zh": self.defect_class_zh,
                "title": self.title, "section": self.section, "section_index": self.section_index}

    def to_dict(self) -> dict:
        return asdict(self) | {"defect_class_zh": self.defect_class_zh}


def key_phrases(text: str) -> list[str]:
    """正文中“- **关键词**：说明”列表项的关键词，按出现顺序。"""
    return [m.group("phrase").strip() for m in _KEY_PHRASE_RE.finditer(text)]


def _front_matter(text: str, path: Path) -> tuple[dict[str, str], str]:
    match = _FRONT_MATTER_RE.match(text)
    if match is None:
        raise ValueError(f"{path} 缺少开头的 front matter（--- 之间的 defect_class、defect_class_zh）")
    values = {}
    for line in match.group("body").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            key, sep, value = line.partition(":")
            if not sep:
                raise ValueError(f"{path} 的 front matter 行 {line!r} 应为“键: 值”")
            values[key.strip()] = value.split("#", 1)[0].strip()
    return values, text[match.end():]


def parse_process_doc(path: str | Path) -> ProcessDoc:
    """读取并校验一份工艺文件（格式见模块说明）。"""
    path = Path(path)
    meta, body = _front_matter(path.read_text(encoding="utf-8").replace("\r\n", "\n"), path)
    defect_class = meta.get("defect_class", "")
    if defect_class not in CLASS_NAMES:
        raise ValueError(f"{path} 的 defect_class {defect_class!r} 不是 NEU 缺陷类别，可选：{', '.join(CLASS_NAMES)}")
    if meta.get("defect_class_zh") != CLASS_ZH[defect_class]:
        raise ValueError(f"{path} 的 defect_class_zh 应为 {CLASS_ZH[defect_class]}，实际为 {meta.get('defect_class_zh')!r}")

    title, sections, current, lines = None, [], None, []

    def close() -> None:
        if current is not None:
            sections.append(Section(current, "\n".join(lines).strip()))

    for line in body.split("\n"):
        if line.startswith("## "):
            close()
            current, lines = line[3:].strip(), []
        elif line.startswith("# ") and title is None and current is None:
            title = line[2:].strip()
        elif current is not None:
            lines.append(line)
    close()

    if not title:
        raise ValueError(f"{path} 缺少一级标题（# ……）")
    names = [s.name for s in sections]
    if sorted(names) != sorted(SECTIONS):
        raise ValueError(f"{path} 的二级标题应恰好为 {'、'.join(SECTIONS)} 各一次，实际为 {'、'.join(names) or '无'}")
    empty = [s.name for s in sections if not s.text]
    if empty:
        raise ValueError(f"{path} 中“{'、'.join(empty)}”一节没有正文")
    if not key_phrases(next(s.text for s in sections if s.name == SECTION_CAUSES)):
        raise ValueError(f"{path} 的“{SECTION_CAUSES}”一节应有“- **关键词**：说明”格式的列表项")
    return ProcessDoc(project_relative(path), defect_class, title, tuple(sections))


def load_process_docs(docs_dir: str | Path) -> list[ProcessDoc]:
    """读取目录下全部 .md 工艺文件（按缺陷类别 ID 排序）；6 个缺陷类别须各有恰好一份。"""
    docs_dir = Path(docs_dir)
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"找不到工艺文件目录 {docs_dir}")
    docs = [parse_process_doc(p) for p in sorted(docs_dir.glob("*.md"))]
    by_class: dict[str, list[str]] = {}
    for doc in docs:
        by_class.setdefault(doc.defect_class, []).append(doc.source)
    duplicated = {c: s for c, s in by_class.items() if len(s) > 1}
    if duplicated:
        raise ValueError(f"同一缺陷类别有多份工艺文件：{duplicated}")
    missing = [name for name in CLASS_NAMES if name not in by_class]
    if missing:
        raise ValueError(f"{docs_dir} 中缺少这些缺陷类别的工艺文件：{', '.join(missing)}")
    return sorted(docs, key=lambda d: CLASS_NAMES.index(d.defect_class))


def chunk_doc(doc: ProcessDoc) -> list[Chunk]:
    return [Chunk(f"{doc.defect_class}#{i}", doc.source, doc.defect_class, doc.title, s.name, i, s.text)
            for i, s in enumerate(doc.sections)]


def chunk_docs(docs: Iterable[ProcessDoc]) -> list[Chunk]:
    """全部工艺文件的块，块 id 不重复。"""
    chunks = [c for doc in docs for c in chunk_doc(doc)]
    ids = [c.chunk_id for c in chunks]
    if len(set(ids)) != len(ids):
        raise ValueError("块 id 重复（同一缺陷类别有多份工艺文件？）")
    return chunks


def load_chunks(docs_dir: str | Path) -> list[Chunk]:
    return chunk_docs(load_process_docs(docs_dir))


def summarize_causes(causes: str, actions: str | None = None, max_chars: int = 160,
                     source: str | None = None) -> str:
    """关联工艺原因摘要（不用大模型）：“可能的工艺原因”的关键词，加“处置措施”的关键词，末尾注明来源。

    关键词取“- **关键词**：说明”列表项；没有这种列表项时取正文开头。超过 max_chars 个字符时截断（来源不计入）。
    """
    phrases = key_phrases(causes) or [causes.strip().splitlines()[0]]
    text = f"{SECTION_CAUSES}：{'、'.join(phrases)}"
    if actions:
        action_phrases = key_phrases(actions)
        if action_phrases:
            text += f"；{SECTION_ACTIONS}：{'、'.join(action_phrases)}"
    if len(text) > max_chars:
        text = text[:max(max_chars - 1, 1)] + "…"
    return text + (f"（来源：{source}）" if source else "")
