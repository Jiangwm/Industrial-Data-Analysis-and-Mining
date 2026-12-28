"""工艺文件 RAG（工单 #15）：读取 docs/process/ 的工艺文件，按节分块，用本地中文 embedding 模型写入 Chroma，供检索与
缺陷预警的关联工艺原因摘要使用。

    index = ProcessDocIndex.from_config(load_config("configs/neu.toml"))   # [rag] 设置
    index.build(load_chunks("docs/process"))                              # 入库（幂等）
    index.search("划痕一般是什么原因造成的？", k=3, defect_class=None)        # → RetrievedChunk 列表（来源、类别、节名、分数、正文）
    index.cause_lookup("scratches")                                       # → 关联工艺原因摘要，接到 QualityService(cause_lookup=...)

命令行见 idam.neu.rag.cli（python -m idam.neu.rag build / query / eval）。
"""

from idam.neu.rag.documents import (
    SECTION_ACTIONS,
    SECTION_CAUSES,
    SECTION_CHECKS,
    SECTION_DESCRIPTION,
    SECTION_PREVENTION,
    SECTIONS,
    Chunk,
    ProcessDoc,
    Section,
    chunk_doc,
    chunk_docs,
    key_phrases,
    load_chunks,
    load_process_docs,
    parse_process_doc,
    summarize_causes,
)
from idam.neu.rag.store import (
    BGE_ZH_QUERY_INSTRUCTION,
    BUILD_HINT,
    MAX_K,
    Embedder,
    EmbeddingUnavailable,
    IndexNotBuilt,
    ProcessDocIndex,
    RagSettings,
    RetrievedChunk,
    SentenceTransformerEmbedder,
    default_embedder,
)

__all__ = [
    "SECTION_ACTIONS", "SECTION_CAUSES", "SECTION_CHECKS", "SECTION_DESCRIPTION", "SECTION_PREVENTION", "SECTIONS",
    "Chunk", "ProcessDoc", "Section", "chunk_doc", "chunk_docs", "key_phrases", "load_chunks", "load_process_docs",
    "parse_process_doc", "summarize_causes",
    "BGE_ZH_QUERY_INSTRUCTION", "BUILD_HINT", "MAX_K", "Embedder", "EmbeddingUnavailable", "IndexNotBuilt", "ProcessDocIndex",
    "RagSettings", "RetrievedChunk", "SentenceTransformerEmbedder", "default_embedder",
]
