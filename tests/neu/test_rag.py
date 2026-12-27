"""工艺文件 RAG（idam.neu.rag）：分块、幂等入库、按缺陷类别过滤的检索、关联工艺原因摘要与命令行。

用假 embedding（tests/conftest.py 的 HashEmbedder）和临时目录的 Chroma，不下载、不加载 bge 模型。真实模型上
“划痕一般是什么原因造成的？”的 top-1 由验收脚本检查（python -m idam.agents.quality_acceptance）。
"""

import json
import re

import pandas as pd
import pytest

from idam.config import load_config, project_path
from idam.neu.metadata import CLASS_NAMES, CLASS_ZH
from idam.neu.quality.cli import process_cause_lookup
from idam.neu.rag import (
    SECTION_ACTIONS,
    SECTION_CAUSES,
    SECTION_DESCRIPTION,
    SECTIONS,
    EmbeddingUnavailable,
    IndexNotBuilt,
    ProcessDocIndex,
    RagSettings,
    SentenceTransformerEmbedder,
    key_phrases,
    load_chunks,
    load_process_docs,
    parse_process_doc,
)
from idam.neu.rag.cli import main

DOCS = project_path("docs/process")
DOC = """---
defect_class: {name}
defect_class_zh: {zh}
---

# {zh}工艺文件

> 说明。

{sections}
"""


def write_doc(path, name="scratches", zh="划痕", sections=SECTIONS):
    body = "\n\n".join(f"## {s}\n\n- **{s}关键词**：说明。" for s in sections)
    path.write_text(DOC.format(name=name, zh=zh, sections=body), encoding="utf-8")
    return path


def cause_phrases(defect_class: str) -> list[str]:
    doc = next(d for d in load_process_docs(DOCS) if d.defect_class == defect_class)
    return key_phrases(doc.section(SECTION_CAUSES).text)


# ---------- 分块 ----------


def test_the_six_process_docs_are_chunked_by_section():
    docs = load_process_docs(DOCS)
    assert [d.defect_class for d in docs] == list(CLASS_NAMES)
    for doc in docs:
        assert doc.source == f"docs/process/{doc.defect_class}.md"
        assert doc.title == f"{CLASS_ZH[doc.defect_class]}工艺文件"
        assert sorted(s.name for s in doc.sections) == sorted(SECTIONS)
        assert len(key_phrases(doc.section(SECTION_CAUSES).text)) >= 3
        assert key_phrases(doc.section(SECTION_ACTIONS).text)
        text = (DOCS / f"{doc.defect_class}.md").read_text(encoding="utf-8")
        assert "不是权威工艺标准" in text                                 # 每份文件都声明为实训自编资料
        assert 400 <= len(re.sub(r"\s", "", text.split("---", 2)[2])) <= 800

    chunks = load_chunks(DOCS)
    assert len(chunks) == 6 * len(SECTIONS) and len({c.chunk_id for c in chunks}) == len(chunks)
    scratches = {c.section: c for c in chunks if c.defect_class == "scratches"}
    assert set(scratches) == set(SECTIONS)
    cause = scratches[SECTION_CAUSES]
    assert cause.chunk_id == f"scratches#{cause.section_index}" and cause.source == "docs/process/scratches.md"
    assert cause.embedding_text.startswith("划痕工艺文件：可能的工艺原因\n") and "辊道" in cause.text
    assert all("不是权威工艺标准" not in c.text and not c.text.startswith("#") for c in chunks)   # 说明不入库


@pytest.mark.parametrize("change, match", [
    (lambda p: p.write_text("# 没有 front matter\n", encoding="utf-8"), "front matter"),
    (lambda p: write_doc(p, zh="划伤"), "defect_class_zh"),
    (lambda p: write_doc(p, name="dents", zh="凹坑"), "不是 NEU 缺陷类别"),
    (lambda p: write_doc(p, sections=SECTIONS[:-1]), "二级标题"),
    (lambda p: write_doc(p, sections=(*SECTIONS, SECTION_CAUSES)), "二级标题"),
])
def test_malformed_docs_are_rejected(tmp_path, change, match):
    path = tmp_path / "doc.md"
    change(path)
    with pytest.raises(ValueError, match=match):
        parse_process_doc(path)


def test_every_class_needs_exactly_one_doc(tmp_path):
    for name in CLASS_NAMES[:-1]:
        write_doc(tmp_path / f"{name}.md", name, CLASS_ZH[name])
    with pytest.raises(ValueError, match="scratches"):
        load_process_docs(tmp_path)
    write_doc(tmp_path / "scratches.md")
    assert len(load_process_docs(tmp_path)) == 6
    write_doc(tmp_path / "scratches_copy.md")
    with pytest.raises(ValueError, match="多份"):
        load_process_docs(tmp_path)


# ---------- 入库与检索 ----------


def test_ingestion_is_idempotent(tmp_path, fake_embedder):
    chunks = load_chunks(DOCS)
    index = ProcessDocIndex(tmp_path / "chroma", embedder=fake_embedder)
    first = index.build(chunks)
    second = index.build(chunks)
    assert first["n_chunks"] == second["n_chunks"] == 30 == index.count()
    assert second["removed"] == [] and not second["recreated"] and first["n_docs"] == 6
    assert sorted(c.chunk_id for c in index.chunks()) == sorted(c.chunk_id for c in chunks)   # 没有重复

    reopened = ProcessDocIndex(tmp_path / "chroma", embedder=fake_embedder)      # 持久化：新实例读到同样的块
    assert reopened.count() == 30 and reopened.embedding_model() == "fake-hash"

    shrunk = index.build(chunks[1:])                                             # 文件中已不存在的块被删除
    assert shrunk["n_chunks"] == 29 and shrunk["removed"] == [chunks[0].chunk_id]
    assert index.build(chunks)["n_chunks"] == 30

    other = type(fake_embedder)("other-hash", dim=32)                            # 换 embedding 模型：重建 collection
    rebuilt = ProcessDocIndex(tmp_path / "chroma", embedder=other).build(chunks)
    assert rebuilt["recreated"] and rebuilt["n_chunks"] == 30 and rebuilt["dimension"] == 32
    with pytest.raises(ValueError, match="重新运行"):                             # 旧模型不能再检索新索引
        index.search("划痕", k=3)


def test_search_filters_by_defect_class_and_section(process_index):
    hits = process_index.search("一般是什么原因造成的？", k=5, defect_class="scratches")
    assert len(hits) == 5 and {h.defect_class for h in hits} == {"scratches"}
    assert [h.rank for h in hits] == [1, 2, 3, 4, 5]
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert all(-1.0 <= h.score <= 1.0 and h.source == "docs/process/scratches.md" and h.text for h in hits)
    assert {h.section for h in hits} == set(SECTIONS)

    assert {h.defect_class for h in process_index.search("原因", k=5, defect_class="划痕")} == {"scratches"}  # 中文名
    only = process_index.search("原因", k=6, section=SECTION_CAUSES)
    assert {h.section for h in only} == {SECTION_CAUSES} and {h.defect_class for h in only} == set(CLASS_NAMES)
    both = process_index.search("原因", k=3, defect_class="inclusion", section=SECTION_DESCRIPTION)
    assert [(h.defect_class, h.section) for h in both] == [("inclusion", SECTION_DESCRIPTION)]
    assert both[0].to_dict()["defect_class_zh"] == "夹杂"

    for kwargs, match in (({"defect_class": "dents"}, "未知的缺陷类别"), ({"section": "结论"}, "未知的节名"),
                          ({"k": 0}, "k 应在"), ({"k": 11}, "k 应在")):
        with pytest.raises(ValueError, match=match):
            process_index.search("原因", **kwargs)
    with pytest.raises(ValueError, match="不能为空"):
        process_index.search("  ")


def test_cause_lookup_returns_the_cause_section_of_that_class(process_index, fake_embedder):
    calls = len(fake_embedder.calls)
    for name in CLASS_NAMES:
        summary = process_index.cause_lookup(name)
        assert summary == process_index.cause_summary(name)                     # 只由工艺文件决定，每次相同
        assert summary.startswith(f"{SECTION_CAUSES}：{'、'.join(cause_phrases(name))}；{SECTION_ACTIONS}：")
        assert summary.endswith(f"（来源：docs/process/{name}.md · {SECTION_CAUSES}、{SECTION_ACTIONS}）")
    assert len(fake_embedder.calls) == calls                                    # 按元数据取，不做 embedding

    no_model = ProcessDocIndex(process_index.persist_dir)                       # 没有 embedding 模型也能取摘要
    assert no_model.cause_lookup("scratches") == process_index.cause_lookup("scratches")
    with pytest.raises(EmbeddingUnavailable):
        no_model.search("划痕")
    assert len(ProcessDocIndex(process_index.persist_dir, cause_max_chars=30).cause_summary("crazing")
               .split("（来源")[0]) == 30                                       # 截断到 cause_max_chars


def test_warnings_get_the_cause_summary_through_the_quality_service(plant, process_index):
    p = plant(cause_lookup=process_index.cause_lookup)
    result = p.produce((1, "scratches"), (2, "inclusion"), (1, "scratches"), (1, "scratches"))
    (warning,) = result.new_warnings
    assert warning.defect_class == "scratches"
    assert warning.cause_summary == process_index.cause_lookup("scratches")
    assert "输送辊道摩擦" in warning.cause_summary
    listed = p.queries.recent_warnings()["warnings"]
    assert listed[0]["cause_summary"] == warning.cause_summary


def test_missing_index_and_model_are_reported(tmp_path, fake_embedder):
    missing = ProcessDocIndex(tmp_path / "nothing", embedder=fake_embedder)
    assert not missing.exists and not (tmp_path / "nothing").exists()           # 只读打开时不新建目录
    for call in (lambda: missing.search("划痕"), lambda: missing.cause_lookup("scratches"), missing.count):
        with pytest.raises(IndexNotBuilt, match="rag build"):
            call()
    # 本地没有缓存且不允许下载：报 EmbeddingUnavailable，不联网
    embedder = SentenceTransformerEmbedder(str(tmp_path / "no-such-model"), allow_download=False)
    with pytest.raises(EmbeddingUnavailable, match="rag build"):
        embedder.embed_query("划痕")


# ---------- 配置与命令行 ----------

CONFIG = """
results_dir = "{results}"

[quality]
n_machines = 2

[rag]
docs_dir = "{docs}"
persist_dir = "{results}/rag/chroma"
embedding_model = "fake-hash"
top_k = 2
"""


def test_project_rag_config():
    settings = RagSettings.from_config(load_config("configs/neu.toml")["rag"])
    assert settings.embedding_model == "BAAI/bge-small-zh-v1.5" and settings.docs_dir == "docs/process"
    assert settings.persist_dir.startswith("results/") and project_path(settings.docs_dir).is_dir()
    with pytest.raises(ValueError, match="未知的设置"):
        RagSettings.from_config({"embeding_model": "x"})
    with pytest.raises(ValueError, match="top_k"):
        RagSettings(top_k=0)


def test_cli_build_query_and_cause_lookup_for_the_quality_cli(tmp_path, fake_embedder, capsys):
    results = tmp_path / "results"
    config_path = tmp_path / "neu.toml"
    config_path.write_text(CONFIG.format(results=results.as_posix(), docs=DOCS.as_posix()), encoding="utf-8")
    config = load_config(config_path)
    lookup, note = process_cause_lookup(config)
    assert lookup is None and "rag build" in note                                # 还没有索引：质检命令行照常运行

    first = main(["build", "--config", str(config_path)], embedder=fake_embedder)
    again = main(["build", "--config", str(config_path)], embedder=fake_embedder)
    assert first["n_chunks"] == again["n_chunks"] == 30 and again["removed"] == []
    chunks = pd.read_csv(results / "rag" / "chunks.csv")
    assert len(chunks) == 30 and set(chunks["defect_class"]) == set(CLASS_NAMES)
    saved = json.loads((results / "rag" / "build.json").read_text(encoding="utf-8"))
    assert saved["n_chunks"] == 30 and saved["per_class"]["scratches"] == list(SECTIONS)
    assert "已入库 6 份工艺文件、30 块" in capsys.readouterr().out

    hits = main(["query", "--config", str(config_path), "划痕的原因", "--defect-class", "scratches"], embedder=fake_embedder)
    assert len(hits) == 2 and {h.defect_class for h in hits} == {"scratches"}   # k 默认取 [rag] top_k
    assert "docs/process/scratches.md" in capsys.readouterr().out

    lookup, _ = process_cause_lookup(config)
    assert lookup("scratches") == ProcessDocIndex(results / "rag" / "chroma").cause_lookup("scratches")
    with pytest.raises(SystemExit, match="未知的缺陷类别"):
        main(["query", "--config", str(config_path), "原因", "--defect-class", "dents"], embedder=fake_embedder)
