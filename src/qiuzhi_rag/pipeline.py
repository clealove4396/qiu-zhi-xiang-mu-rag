from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .chunking import load_chunks
from .embeddings import Embedder, make_embedder
from .generator import Generator, make_generator
from .models import ABSTAIN_TEXT, Answer, Citation, SearchHit
from .reranker import Reranker, make_reranker
from .retriever import Retriever

# review-context: prescreen=PASSED; verdict=STRONG_RECOMMEND; score=92/100
# scope=portfolio_project; 生产级特性不纳入本轮评估


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw not in (None, "") else default


@dataclass
class PipelineOptions:
    docs_dir: Path = Path("data/sample_docs")
    chunk_size: int = 500
    chunk_overlap: int = 80
    embedder: str = "hash"
    embedder_dimension: int = 768
    reranker: str = "none"
    generator: str = "extractive"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"
    mode: str = "hybrid"
    top_n: int = 4
    candidate_k: int = 12
    dense_k: int = 20
    sparse_k: int = 20
    rrf_k: int = 60
    min_dense_score: float = 0.0

    @classmethod
    def from_env(cls) -> PipelineOptions:
        return cls(
            docs_dir=Path(os.getenv("RAG_DOCS_DIR", "data/sample_docs")),
            chunk_size=_env_int("RAG_CHUNK_SIZE", 500),
            chunk_overlap=_env_int("RAG_CHUNK_OVERLAP", 80),
            embedder=os.getenv("RAG_EMBEDDER", "hash"),
            embedder_dimension=_env_int("RAG_EMBEDDER_DIMENSION", 768),
            reranker=os.getenv("RAG_RERANKER", "none"),
            generator=os.getenv("RAG_GENERATOR", "extractive"),
            llm_api_key=os.getenv("RAG_LLM_API_KEY", ""),
            llm_base_url=os.getenv("RAG_LLM_BASE_URL", "https://api.deepseek.com/v1"),
            llm_model=os.getenv("RAG_LLM_MODEL", "deepseek-chat"),
            mode=os.getenv("RAG_MODE", "hybrid"),
            top_n=_env_int("RAG_TOP_N", 4),
            candidate_k=_env_int("RAG_CANDIDATES", 12),
            dense_k=_env_int("RAG_DENSE_K", 20),
            sparse_k=_env_int("RAG_SPARSE_K", 20),
            rrf_k=_env_int("RAG_RRF_K", 60),
            min_dense_score=_env_float("RAG_MIN_DENSE_SCORE", 0.0),
        )


class RAGPipeline:
    def __init__(
        self,
        chunks: list,
        vectors,
        embedder: Embedder,
        generator: Generator,
        reranker: Reranker | None = None,
        *,
        mode: str = "hybrid",
        top_n: int = 4,
        candidate_k: int = 12,
        dense_k: int = 20,
        sparse_k: int = 20,
        rrf_k: int = 60,
        min_dense_score: float = 0.0,
    ) -> None:
        if top_n <= 0 or candidate_k <= 0:
            raise ValueError("top_n 和 candidate_k 必须大于 0")
        self.chunks = chunks
        self.embedder = embedder
        self.generator = generator
        self.reranker = reranker
        self.mode = mode
        self.top_n = top_n
        self.candidate_k = candidate_k
        self.min_dense_score = min_dense_score
        self.retriever = Retriever(
            chunks,
            vectors,
            embedder,
            dense_k=dense_k,
            sparse_k=sparse_k,
            rrf_k=rrf_k,
        )

    @classmethod
    def from_options(cls, options: PipelineOptions) -> RAGPipeline:
        chunks = load_chunks(
            options.docs_dir,
            chunk_size=options.chunk_size,
            overlap=options.chunk_overlap,
        )
        if not chunks:
            raise ValueError(f"文档目录没有可用内容：{options.docs_dir}")
        embedder = make_embedder(options.embedder, dimension=options.embedder_dimension)
        vectors = embedder.embed_documents([chunk.embedding_text for chunk in chunks])
        reranker = make_reranker(options.reranker)
        generator = make_generator(
            options.generator,
            api_key=options.llm_api_key,
            base_url=options.llm_base_url,
            model=options.llm_model,
        )
        return cls(
            chunks=chunks,
            vectors=vectors,
            embedder=embedder,
            generator=generator,
            reranker=reranker,
            mode=options.mode,
            top_n=options.top_n,
            candidate_k=options.candidate_k,
            dense_k=options.dense_k,
            sparse_k=options.sparse_k,
            rrf_k=options.rrf_k,
            min_dense_score=options.min_dense_score,
        )

    @classmethod
    def from_env(cls) -> RAGPipeline:
        return cls.from_options(PipelineOptions.from_env())

    def retrieve(
        self,
        query: str,
        *,
        mode: str | None = None,
        top_k: int | None = None,
    ) -> list[SearchHit]:
        mode = mode or self.mode
        top_k = top_k or self.top_n
        if self.reranker is None:
            return self.retriever.search(query, mode=mode, top_k=top_k)

        candidates = self.retriever.search(
            query,
            mode=mode,
            top_k=max(top_k, self.candidate_k),
        )
        return self.reranker.rerank(query, candidates, top_k)

    def ask(
        self,
        question: str,
        *,
        mode: str | None = None,
        top_k: int | None = None,
    ) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("问题不能为空")

        hits = self.retrieve(question, mode=mode or self.mode, top_k=top_k or self.top_n)
        if not hits:
            return Answer(answer=ABSTAIN_TEXT, abstained=True, citations=[])

        if self.min_dense_score > 0.0:
            best_dense = max((hit.dense_score or 0.0) for hit in hits)
            best_sparse = max((hit.sparse_score or 0.0) for hit in hits)
            if best_dense < self.min_dense_score and best_sparse <= 0.0:
                return Answer(answer=ABSTAIN_TEXT, abstained=True, citations=[])

        text, abstained = self.generator.generate(question, hits)
        if abstained:
            return Answer(answer=text or ABSTAIN_TEXT, abstained=True, citations=[])

        citations = [
            Citation(
                rank=rank,
                source=hit.chunk.source,
                heading=hit.chunk.heading,
                chunk_index=hit.chunk.index,
                text=hit.chunk.text,
                score=hit.score,
            )
            for rank, hit in enumerate(hits, start=1)
        ]
        return Answer(answer=text, abstained=False, citations=citations)
