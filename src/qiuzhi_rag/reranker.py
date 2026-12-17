from __future__ import annotations

from typing import Protocol

import numpy as np

from .models import SearchHit


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]: ...


class IdentityReranker:
    """不改变顺序的重排器，用于明确记录“未启用重排”的基线。"""

    name = "identity"

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        return sorted(hits, key=lambda h: (-h.score, h.chunk.chunk_id))[:top_k]


class CrossEncoderReranker:
    """可选的真实交叉编码器重排，需要安装 .[ml]。"""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - 可选依赖
            raise RuntimeError(
                "启用 cross-encoder 重排需要安装可选依赖：pip install -e '.[ml]'"
            ) from exc
        self.model_name = model_name
        self.model = CrossEncoder(model_name)
        self.name = f"cross-encoder:{model_name}"

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        if not hits:
            return []
        pairs = [(query, hit.chunk.embedding_text) for hit in hits]
        raw_scores = np.asarray(self.model.predict(pairs), dtype=np.float32).reshape(-1)
        for hit, score in zip(hits, raw_scores, strict=True):
            hit.rerank_score = float(score)
            hit.score = float(score)
        return sorted(
            hits,
            key=lambda h: (-h.score, -(h.rrf_score or 0.0), h.chunk.chunk_id),
        )[:top_k]


def make_reranker(kind: str = "none") -> Reranker | None:
    kind = kind.strip().lower()
    if kind in {"", "none"}:
        return None
    if kind == "identity":
        return IdentityReranker()
    if kind in {"cross-encoder", "cross_encoder", "crossencoder", "bge"}:
        return CrossEncoderReranker()
    raise ValueError(f"未知 reranker：{kind}（可选 none / identity / cross-encoder）")
