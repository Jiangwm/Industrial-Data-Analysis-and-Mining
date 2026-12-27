"""工艺文件 RAG 命令行：入库、检索与查询指令的对比。

用法（在项目根目录）：
    python -m idam.neu.rag build                                   # 读取 [rag] docs_dir 的工艺文件，分块、embedding 后写入 Chroma
    python -m idam.neu.rag query "划痕一般是什么原因造成的？"        # 检索前 k 块（-k、--defect-class、--section 可选）
    python -m idam.neu.rag eval                                    # 在固定问题集上比较加与不加 bge 查询指令的 top-1 结果

设置在 configs/neu.toml 的 [rag]。build 第一次运行时从 Hugging Face 下载 embedding 模型到默认缓存目录（用户目录下）；
query、eval 只用本地缓存。输出写在 persist_dir 的上一级目录（默认 results/neu/rag/）：
    chroma/                 Chroma 持久化目录
    chunks.csv              入库的块：块 id、来源文件、缺陷类别、节名、正文字数
    build.json              最近一次 build 的结果（块数、文件数、模型、向量维度、删除的旧块）
    retrieval_eval.json     eval 的逐题结果与汇总
"""

import argparse
import json
import sys

import pandas as pd

from idam.config import load_config, project_path
from idam.neu.metadata import CLASS_ZH
from idam.neu.rag.documents import load_chunks
from idam.neu.rag.store import (
    BGE_ZH_QUERY_INSTRUCTION,
    EmbeddingUnavailable,
    Embedder,
    ProcessDocIndex,
    RagSettings,
    default_embedder,
)

DEFAULT_CONFIG = "configs/neu.toml"

# eval 的问题集：每个缺陷类别 2 个短问句，期望 top-1 为该类别的工艺文件，期望的节为问题所问的内容（原因、检查、处置）。
# 问题由编写工艺文件的人给出，用词与文件接近，结果偏乐观，只用于比较查询指令与发现明显的检索错误。
EVAL_QUERIES = (
    ("划痕一般是什么原因造成的？", "scratches", "可能的工艺原因"),
    ("带钢表面出现沿轧制方向的细长沟槽，应该检查哪些部件？", "scratches", "检查要点"),
    ("轧入氧化皮是怎么产生的？", "rolled-in_scale", "可能的工艺原因"),
    ("表面有压入的黑色鱼鳞状斑迹怎么处理？", "rolled-in_scale", "处置措施"),
    ("龟裂缺陷的成因有哪些？", "crazing", "可能的工艺原因"),
    ("钢板表面出现网状细小裂纹该怎么办？", "crazing", "处置措施"),
    ("夹杂缺陷是从哪里来的？", "inclusion", "可能的工艺原因"),
    ("结晶器卷渣会造成什么表面缺陷？", "inclusion", "可能的工艺原因"),
    ("斑块缺陷可能是什么原因？", "patches", "可能的工艺原因"),
    ("带钢表面局部颜色发暗的大片区域如何处置？", "patches", "处置措施"),
    ("麻点是怎么形成的？", "pitted_surface", "可能的工艺原因"),
    ("表面密集的细小凹坑应该检查什么？", "pitted_surface", "检查要点"),
)


def out_dir(settings: RagSettings):
    return project_path(settings.persist_dir).parent


def build(config: dict, embedder: Embedder | None = None) -> dict:
    """入库：读取并校验工艺文件、分块、写入 Chroma，写出 chunks.csv 与 build.json。"""
    settings = RagSettings.from_config(config.get("rag", {}))
    chunks = load_chunks(project_path(settings.docs_dir))
    index = ProcessDocIndex.from_config(config, embedder or default_embedder(settings, allow_download=True))
    result = index.build(chunks)
    result["docs_dir"] = settings.docs_dir
    result["per_class"] = {c.defect_class: [x.section for x in chunks if x.defect_class == c.defect_class]
                           for c in chunks}
    folder = out_dir(settings)
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"chunk_id": c.chunk_id, "source": c.source, "defect_class": c.defect_class,
                   "defect_class_zh": c.defect_class_zh, "section": c.section, "n_chars": len(c.text)}
                  for c in chunks]).to_csv(folder / "chunks.csv", index=False)
    (folder / "build.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def evaluate(index: ProcessDocIndex, queries=EVAL_QUERIES) -> dict:
    """index 的 embedder 上逐题检索：
    - 不过滤、k = 6：top-1 的类别与分数，正确类别与其他类别最高分之差（margin）；
    - 限定为正确类别（智能体知道问的是哪类缺陷时的用法）：期望的节是否排在第 1、前 3。
    """
    rows = []
    for query, expected, expected_section in queries:
        hits = index.search(query, k=6)
        best_by_class: dict[str, float] = {}
        for h in hits:
            best_by_class.setdefault(h.defect_class, h.score)
        others = [s for c, s in best_by_class.items() if c != expected]
        sections = [h.section for h in index.search(query, k=5, defect_class=expected)]
        rows.append({
            "query": query, "expected": expected, "expected_section": expected_section,
            "top1_class": hits[0].defect_class, "top1_section": hits[0].section, "top1_source": hits[0].source,
            "top1_score": hits[0].score, "correct": hits[0].defect_class == expected,
            "expected_best_score": best_by_class.get(expected),
            "margin": None if expected not in best_by_class else round(best_by_class[expected] - max(others, default=0.0), 4),
            "filtered_sections": sections,
            "section_top1": sections[0] == expected_section, "section_top3": expected_section in sections[:3],
        })
    margins = [r["margin"] for r in rows if r["margin"] is not None]
    return {
        "n_queries": len(rows), "top1_correct": sum(r["correct"] for r in rows),
        "mean_top1_score": round(sum(r["top1_score"] for r in rows) / len(rows), 4),
        "mean_margin": round(sum(margins) / len(margins), 4) if margins else None,
        "min_margin": min(margins) if margins else None,
        "section_top1": sum(r["section_top1"] for r in rows), "section_top3": sum(r["section_top3"] for r in rows),
        "queries": rows,
    }


def run_eval(config: dict, embedder=None) -> dict:
    """比较加与不加查询指令：embedder 需有 with_query_instruction（默认的 SentenceTransformerEmbedder）。"""
    settings = RagSettings.from_config(config.get("rag", {}))
    base = embedder or default_embedder(settings)
    index = ProcessDocIndex.from_config(config, base)
    instruction = settings.query_instruction or BGE_ZH_QUERY_INSTRUCTION
    variants = {"with_instruction": base.with_query_instruction(instruction),
                "without_instruction": base.with_query_instruction("")}
    result = {"embedding_model": base.name, "configured_instruction": settings.query_instruction,
              "instruction": instruction}
    for name, variant in variants.items():
        result[name] = evaluate(index.with_embedder(variant))
    folder = out_dir(settings)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "retrieval_eval.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _print_hits(hits) -> None:
    for h in hits:
        text = h.text.replace("\n", " ")
        print(f"{h.rank}. score {h.score:.4f}  {h.source} · {h.section}（{h.defect_class_zh}）")
        print(f"   {text[:90]}{'…' if len(text) > 90 else ''}")


def main(argv: list[str] | None = None, embedder: Embedder | None = None) -> dict | list:
    """embedder 只供测试注入假 embedding；不给出时用 [rag] 的模型。返回 build 的结果或检索结果。"""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=DEFAULT_CONFIG, help=f"配置文件（默认 {DEFAULT_CONFIG}）")
    parser = argparse.ArgumentParser(prog="python -m idam.neu.rag", description="工艺文件 RAG：入库与检索")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", parents=[common], help="读取工艺文件，分块、embedding 后写入 Chroma（幂等）")
    query = commands.add_parser("query", parents=[common], help="检索工艺文件")
    query.add_argument("text", help="问题，如：划痕一般是什么原因造成的？")
    query.add_argument("-k", type=int, help="返回的块数，默认取 [rag] 的 top_k")
    query.add_argument("--defect-class", help="只在该缺陷类别（英文或中文名）的工艺文件中检索")
    query.add_argument("--section", help="只检索该节，如：可能的工艺原因")
    commands.add_parser("eval", parents=[common], help="在固定问题集上比较加与不加查询指令的检索结果")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    settings = RagSettings.from_config(config.get("rag", {}))
    try:
        if args.command == "build":
            result = build(config, embedder)
            print(f"已入库 {result['n_docs']} 份工艺文件、{result['n_chunks']} 块（{result['embedding_model']}，"
                  f"{result['dimension']} 维）到 {result['persist_dir']}"
                  + (f"；删除旧块 {', '.join(result['removed'])}" if result["removed"] else "")
                  + ("；embedding 模型变化，已重建 collection" if result["recreated"] else ""))
            for name, sections in result["per_class"].items():
                print(f"  {CLASS_ZH[name]}（{name}）：{'、'.join(sections)}")
            return result
        if args.command == "query":
            index = ProcessDocIndex.from_config(config, embedder)
            hits = index.search(args.text, k=args.k or settings.top_k, defect_class=args.defect_class,
                                section=args.section)
            _print_hits(hits)
            return hits
        result = run_eval(config, embedder)
        for name in ("with_instruction", "without_instruction"):
            r = result[name]
            print(f"{name}：top-1 正确 {r['top1_correct']}/{r['n_queries']}，top-1 平均分 {r['mean_top1_score']:.4f}，"
                  f"正确类别领先其他类别的平均差 {r['mean_margin']}，最小差 {r['min_margin']}；"
                  f"限定类别后期望的节排第 1 {r['section_top1']}/{r['n_queries']}、前 3 {r['section_top3']}/{r['n_queries']}")
        return result
    except (FileNotFoundError, ValueError, LookupError, EmbeddingUnavailable) as e:
        raise SystemExit(f"错误：{e}") from None
    finally:
        sys.stdout.flush()


if __name__ == "__main__":
    main()
