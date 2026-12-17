from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Chunk:
    """文档切块。text 只保存正文，embedding_text 额外带标题路径用于检索。"""

    chunk_id: str
    source: str
    heading: str
    index: int
    text: str

    @property
    def embedding_text(self) -> str:
        if self.heading:
            return f"{self.heading}\n{self.text}"
        return self.text


@dataclass
class SearchHit:
    chunk: Chunk
    score: float
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None

    def to_dict(self, rank: int | None = None) -> dict[str, Any]:
        data: dict[str, Any] = {
            "chunk_id": self.chunk.chunk_id,
            "source": self.chunk.source,
            "heading": self.chunk.heading,
            "chunk_index": self.chunk.index,
            "text": self.chunk.text,
            "score": round(float(self.score), 6),
            "dense_score": None
            if self.dense_score is None
            else round(float(self.dense_score), 6),
            "sparse_score": None
            if self.sparse_score is None
            else round(float(self.sparse_score), 6),
            "rrf_score": None if self.rrf_score is None else round(float(self.rrf_score), 6),
            "rerank_score": None
            if self.rerank_score is None
            else round(float(self.rerank_score), 6),
        }
        if rank is not None:
            data["rank"] = rank
        return data


@dataclass(frozen=True)
class Citation:
    rank: int
    source: str
    heading: str
    chunk_index: int
    text: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "source": self.source,
            "heading": self.heading,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "score": round(float(self.score), 6),
        }


@dataclass
class Answer:
    answer: str
    abstained: bool
    citations: list[Citation] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "abstained": self.abstained,
            "citations": [c.to_dict() for c in self.citations],
        }


ABSTAIN_TEXT = "根据现有资料无法确定。"
