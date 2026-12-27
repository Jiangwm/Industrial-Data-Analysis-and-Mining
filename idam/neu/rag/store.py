"""工艺文件的向量索引：本地中文 embedding 模型（默认 bge-small-zh-v1.5）+ 持久化的 Chroma collection。

- 入库（ProcessDocIndex.build）：块的 embedding 由本模块计算后连同正文与元数据一起 upsert，块 id 由文件内容决定
  （见 documents.Chunk），再删掉 collection 中已不存在的块，所以重复入库得到相同的块数、没有重复。collection 的元数据
  记下 embedding 模型名，换模型（向量维度可能不同）时删除后重建。
- 检索（search）：问题加上查询指令（query_instruction）后编码，按余弦相似度取前 k 块，可按缺陷类别、节名过滤；
  score 为余弦相似度（1 − Chroma 的余弦距离）。
- 关联工艺原因摘要（cause_summary / cause_lookup）：按元数据取该缺陷类别的“可能的工艺原因”与“处置措施”两节，
  不做相似度检索、不需要 embedding 模型，结果只由工艺文件决定；摘要由 documents.summarize_causes 截取关键词，不用大模型。

embedding 模型通过 Embedder 接口注入（测试中为不下载模型的假 embedding），默认实现 SentenceTransformerEmbedder 在第一次
编码时才加载模型：先只用本地缓存，没有缓存且允许下载时再从 Hugging Face 下载（命令行 build 允许，质检页与智能体不允许）。
模型缓存在 Hugging Face 的默认缓存目录（用户目录下），不在仓库中。

bge-zh-v1.5 的查询指令：官方建议短问题检索长段落时在问题前加“为这个句子生成表示以用于检索相关文章：”，段落不加；
v1.5 也说明不加指令时检索效果只略有下降。是否使用由 [rag] query_instruction 设置（空字符串表示不加），
python -m idam.neu.rag eval 在固定的问题集上比较加与不加的检索结果；项目配置不加，理由见 configs/neu.toml 与实训报告 5.2 节。
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from idam.config import project_path, project_relative
from idam.neu.metadata import CLASS_NAMES, CLASS_ZH
from idam.neu.rag.documents import SECTION_ACTIONS, SECTION_CAUSES, SECTIONS, Chunk, summarize_causes

BGE_ZH_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："
DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"
DEFAULT_COLLECTION = "process_docs"
MAX_K = 10
SCORE_DECIMALS = 4
BUILD_HINT = "请先运行 python -m idam.neu.rag build"


class IndexNotBuilt(FileNotFoundError):
    """工艺文件索引不存在（还没有入库）。"""


class EmbeddingUnavailable(RuntimeError):
    """embedding 模型无法加载（没有本地缓存且不允许或无法下载）。"""


@dataclass(frozen=True)
class RagSettings:
    """configs/neu.toml 的 [rag]。相对路径以项目根目录为基准。"""

    docs_dir: str = "docs/process"
    persist_dir: str = "results/neu/rag/chroma"
    collection: str = DEFAULT_COLLECTION
    embedding_model: str = DEFAULT_MODEL       # Hugging Face 模型名，或本地模型目录
    query_instruction: str = ""                # 加在问题前的查询指令；项目配置不加，理由见 configs/neu.toml
    device: str = "cpu"
    top_k: int = 3
    cause_max_chars: int = 160

    def __post_init__(self):
        if not 1 <= self.top_k <= MAX_K:
            raise ValueError(f"top_k 应在 1 ~ {MAX_K} 之间，实际为 {self.top_k}")
        if self.cause_max_chars < 20:
            raise ValueError(f"cause_max_chars 应不小于 20，实际为 {self.cause_max_chars}")

    @classmethod
    def from_config(cls, section: Mapping) -> "RagSettings":
        names = {f for f in cls.__dataclass_fields__}
        unknown = set(section) - names
        if unknown:
            raise ValueError(f"[rag] 中有未知的设置 {sorted(unknown)}，可选：{sorted(names)}")
        return cls(**section)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------- embedding ----------


@runtime_checkable
class Embedder(Protocol):
    """embedding 接口。name 写入 collection 的元数据，检索时须与入库时相同。"""

    name: str

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """sentence-transformers 加载的本地模型（默认 bge-small-zh-v1.5），输出归一化向量。

    Args:
        model: Hugging Face 模型名或本地目录（相对路径以项目根目录为基准，存在时按目录加载）。
        query_instruction: 加在问题前的查询指令；块的正文不加。
        device: "cpu"、"cuda" 等。
        allow_download: 本地没有缓存时是否从 Hugging Face 下载。
    """

    def __init__(self, model: str = DEFAULT_MODEL, query_instruction: str = "",
                 device: str = "cpu", allow_download: bool = False):
        self.name = model
        self.query_instruction = query_instruction
        self.device = device
        self.allow_download = allow_download
        self._model = None
        self._owner: SentenceTransformerEmbedder | None = None   # 共用其模型的另一个实例（with_query_instruction）

    def __repr__(self) -> str:
        return f"SentenceTransformerEmbedder({self.name!r}, device={self.device!r})"

    def with_query_instruction(self, instruction: str) -> "SentenceTransformerEmbedder":
        """查询指令不同、共用同一个已加载模型的副本（eval 比较加与不加指令）。"""
        other = SentenceTransformerEmbedder(self.name, instruction, self.device, self.allow_download)
        other._owner = self._owner or self
        return other

    def _location(self) -> str:
        local = project_path(self.name)
        return str(local) if local.exists() else self.name

    def load(self):
        """加载模型（只加载一次）：先只用本地缓存，失败且 allow_download 时再下载。失败时报 EmbeddingUnavailable。"""
        if self._owner is not None:
            return self._owner.load()
        if self._model is not None:
            return self._model
        from sentence_transformers import SentenceTransformer

        attempts = [True, False] if self.allow_download else [True]
        error = None
        for local_only in attempts:
            try:
                self._model = SentenceTransformer(self._location(), device=self.device, local_files_only=local_only)
                return self._model
            except Exception as e:  # noqa: BLE001 OSError、网络错误等，统一转为中文提示
                error = e
        how = "（已尝试从 Hugging Face 下载）" if self.allow_download else "（只使用本地缓存）"
        raise EmbeddingUnavailable(
            f"无法加载 embedding 模型 {self.name}{how}：{type(error).__name__}。"
            "请运行 python -m idam.neu.rag build 下载模型并建立工艺文件索引；"
            "访问 huggingface.co 较慢时可设置环境变量 HF_ENDPOINT=https://hf-mirror.com，或在 [rag] embedding_model 中填写本地模型目录"
        ) from None

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self.load().encode(list(texts), normalize_embeddings=True, convert_to_numpy=True,
                                     show_progress_bar=False)
        return vectors.astype(float).tolist()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([self.query_instruction + text])[0]


def default_embedder(settings: RagSettings, allow_download: bool = False) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(settings.embedding_model, settings.query_instruction, settings.device,
                                       allow_download)


# ---------- 检索结果 ----------


@dataclass(frozen=True)
class RetrievedChunk:
    """检索到的一块。score 为余弦相似度（按元数据直接取出时为 None）。"""

    rank: int
    chunk_id: str
    source: str
    defect_class: str
    title: str
    section: str
    score: float | None
    text: str

    @property
    def defect_class_zh(self) -> str:
        return CLASS_ZH[self.defect_class]

    def to_dict(self) -> dict:
        out = asdict(self)
        out["defect_class_zh"] = self.defect_class_zh
        return out


def _check_class(defect_class: str) -> str:
    from idam.neu.quality.queries import resolve_defect_class

    return resolve_defect_class(defect_class)


# ---------- 索引 ----------


class ProcessDocIndex:
    """工艺文件索引（持久化的 Chroma collection）。

    Args:
        persist_dir: Chroma 的持久化目录（默认 results/neu/rag/chroma，不纳入 git）。
        collection: collection 名。
        embedder: Embedder，或无参的工厂函数（第一次需要 embedding 时才调用，便于界面在模型缺失时仍可打开索引）。
            只用 cause_summary / cause_lookup 时可以不给。
        cause_max_chars: 关联工艺原因摘要的最大字符数（不含来源）。
    """

    def __init__(self, persist_dir: str | Path, collection: str = DEFAULT_COLLECTION,
                 embedder: Embedder | Callable[[], Embedder] | None = None, cause_max_chars: int = 160):
        self.persist_dir = project_path(persist_dir)
        self.collection_name = collection
        self._embedder_source = embedder
        self._embedder: Embedder | None = embedder if isinstance(embedder, Embedder) else None
        self.cause_max_chars = cause_max_chars
        self._client = None

    @classmethod
    def from_config(cls, config: Mapping, embedder: Embedder | Callable[[], Embedder] | None = None,
                    allow_download: bool = False) -> "ProcessDocIndex":
        """按 [rag] 构造；embedder 默认为 [rag] 的 embedding 模型（第一次检索时加载）。"""
        settings = RagSettings.from_config(config.get("rag", {}))
        if embedder is None:
            embedder = default_embedder(settings, allow_download)
        return cls(settings.persist_dir, settings.collection, embedder, settings.cause_max_chars)

    # ---------- 内部 ----------

    @property
    def embedder(self) -> Embedder:
        """embedding 模型；工厂函数只调用一次。没有给出时报 EmbeddingUnavailable。"""
        if self._embedder is None:
            if self._embedder_source is None:
                raise EmbeddingUnavailable("没有配置 embedding 模型，工艺文件检索不可用")
            self._embedder = self._embedder_source()
        return self._embedder

    def _chroma(self, create: bool = False):
        if self._client is None:
            if not create and not self.persist_dir.is_dir():
                raise IndexNotBuilt(f"找不到工艺文件索引 {project_relative(self.persist_dir)}，{BUILD_HINT}")
            import chromadb
            from chromadb.config import Settings

            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir),
                                                     settings=Settings(anonymized_telemetry=False))
        return self._client

    def _collection(self):
        client = self._chroma()
        try:
            return client.get_collection(self.collection_name, embedding_function=None)
        except Exception as e:  # noqa: BLE001 chromadb 的 NotFoundError 随版本变化
            if type(e).__name__ in ("NotFoundError", "InvalidCollectionException", "ValueError"):
                raise IndexNotBuilt(
                    f"工艺文件索引 {project_relative(self.persist_dir)} 中没有 collection {self.collection_name}，{BUILD_HINT}"
                ) from None
            raise

    @staticmethod
    def _chunk(rank: int, chunk_id: str, document: str, meta: Mapping, score: float | None) -> RetrievedChunk:
        return RetrievedChunk(rank, chunk_id, str(meta["source"]), str(meta["defect_class"]), str(meta["title"]),
                              str(meta["section"]), score, document)

    # ---------- 状态 ----------

    @property
    def exists(self) -> bool:
        try:
            self._collection()
        except IndexNotBuilt:
            return False
        return True

    def count(self) -> int:
        return self._collection().count()

    def embedding_model(self) -> str | None:
        """入库时所用 embedding 模型的名称（collection 元数据）。"""
        return (self._collection().metadata or {}).get("embedding_model")

    def chunks(self) -> list[RetrievedChunk]:
        """索引中的全部块（按缺陷类别 ID、节序号排序，score 为 None）。"""
        got = self._collection().get(include=["documents", "metadatas"])
        items = sorted(zip(got["ids"], got["documents"], got["metadatas"]),
                       key=lambda t: (CLASS_NAMES.index(t[2]["defect_class"]), t[2]["section_index"]))
        return [self._chunk(i + 1, cid, doc, meta, None) for i, (cid, doc, meta) in enumerate(items)]

    # ---------- 入库 ----------

    def build(self, chunks: Sequence[Chunk]) -> dict:
        """入库（幂等）：upsert 全部块，删除 collection 中已不存在的块；embedding 模型与已有索引不同时重建 collection。"""
        ids = [c.chunk_id for c in chunks]
        if not ids:
            raise ValueError("没有可入库的块")
        if len(set(ids)) != len(ids):
            raise ValueError("块 id 重复")
        embedder = self.embedder
        vectors = embedder.embed_documents([c.embedding_text for c in chunks])
        client = self._chroma(create=True)
        metadata = {"embedding_model": embedder.name, "description": "工艺文件（每个缺陷类别一份，按二级标题分块）"}
        recreated = False
        try:
            existing = client.get_collection(self.collection_name, embedding_function=None)
        except Exception:  # noqa: BLE001 不存在
            existing = None
        if existing is not None and (existing.metadata or {}).get("embedding_model") != embedder.name:
            client.delete_collection(self.collection_name)
            existing, recreated = None, True
        collection = existing or client.create_collection(
            self.collection_name, embedding_function=None, metadata=metadata,
            configuration={"hnsw": {"space": "cosine"}})
        collection.upsert(ids=ids, embeddings=vectors, documents=[c.text for c in chunks],
                          metadatas=[c.metadata() for c in chunks])
        stale = sorted(set(collection.get(include=[])["ids"]) - set(ids))
        if stale:
            collection.delete(ids=stale)
        return {
            "persist_dir": project_relative(self.persist_dir), "collection": self.collection_name,
            "embedding_model": embedder.name, "dimension": len(vectors[0]), "n_chunks": collection.count(),
            "n_docs": len({c.source for c in chunks}), "removed": stale, "recreated": recreated,
        }

    # ---------- 检索 ----------

    def search(self, query: str, k: int = 3, defect_class: str | None = None,
               section: str | None = None) -> list[RetrievedChunk]:
        """按余弦相似度检索前 k 块（1 ~ MAX_K）；defect_class（英文或中文名）、section（节名）给出时只在其中检索。"""
        query = str(query).strip()
        if not query:
            raise ValueError("检索的问题不能为空")
        k = int(k)
        if not 1 <= k <= MAX_K:
            raise ValueError(f"k 应在 1 ~ {MAX_K} 之间，实际为 {k}")
        conditions = []
        if defect_class is not None:
            conditions.append({"defect_class": _check_class(defect_class)})
        if section is not None:
            if section not in SECTIONS:
                raise ValueError(f"未知的节名 {section!r}，可选：{'、'.join(SECTIONS)}")
            conditions.append({"section": section})
        collection = self._collection()
        built_with = (collection.metadata or {}).get("embedding_model")
        embedder = self.embedder
        if built_with != embedder.name:
            raise ValueError(f"工艺文件索引由 embedding 模型 {built_with} 建立，当前为 {embedder.name}，请重新运行 python -m idam.neu.rag build")
        where = None if not conditions else conditions[0] if len(conditions) == 1 else {"$and": conditions}
        result = collection.query(query_embeddings=[embedder.embed_query(query)], n_results=k, where=where,
                                  include=["documents", "metadatas", "distances"])
        return [self._chunk(i + 1, cid, doc, meta, round(1.0 - float(dist), SCORE_DECIMALS))
                for i, (cid, doc, meta, dist) in enumerate(zip(result["ids"][0], result["documents"][0],
                                                               result["metadatas"][0], result["distances"][0]))]

    def get_section(self, defect_class: str, section: str) -> RetrievedChunk:
        """按元数据取某缺陷类别工艺文件的一节（不做相似度检索）。没有时报 LookupError。"""
        name = _check_class(defect_class)
        got = self._collection().get(where={"$and": [{"defect_class": name}, {"section": section}]},
                                     include=["documents", "metadatas"])
        if not got["ids"]:
            raise LookupError(f"工艺文件索引中没有 {CLASS_ZH[name]}的“{section}”一节，请重新运行 python -m idam.neu.rag build")
        return self._chunk(1, got["ids"][0], got["documents"][0], got["metadatas"][0], None)

    def cause_summary(self, defect_class: str) -> str:
        """关联工艺原因摘要：该缺陷类别工艺文件“可能的工艺原因”与“处置措施”的关键词，注明来源文件与节名。"""
        causes = self.get_section(defect_class, SECTION_CAUSES)
        actions = self.get_section(defect_class, SECTION_ACTIONS)
        return summarize_causes(causes.text, actions.text, self.cause_max_chars,
                                f"{causes.source} · {SECTION_CAUSES}、{SECTION_ACTIONS}")

    def cause_lookup(self, defect_class: str) -> str:
        """质检服务的 cause_lookup 钩子（缺陷类别 → 关联工艺原因摘要），同 cause_summary。"""
        return self.cause_summary(defect_class)

    def with_embedder(self, embedder: Embedder) -> "ProcessDocIndex":
        """同一索引、换一个 embedder（如查询指令不同）的副本。"""
        other = ProcessDocIndex(self.persist_dir, self.collection_name, embedder, self.cause_max_chars)
        other._client = self._client
        return other
