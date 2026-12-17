from __future__ import annotations

import pytest

from qiuzhi_rag.chunking import chunk_document
from qiuzhi_rag.embeddings import HashingEmbedder
from qiuzhi_rag.reranker import IdentityReranker
from qiuzhi_rag.retriever import Retriever
from qiuzhi_rag.tokenization import BM25Index, tokenize


def _build_retriever() -> Retriever:
    chunks = chunk_document(
        "# 年假\n正式员工入职满一年后享有 10 天带薪年假。",
        "leave.md",
    )
    chunks += chunk_document(
        "# 错误码\n错误码 QW-4291 表示触发限流，请等待 3 秒后重试。",
        "api.md",
    )
    chunks += chunk_document(
        "# 密码\n员工账号密码长度至少 16 位，并开启多因素认证。",
        "security.md",
    )
    embedder = HashingEmbedder(dimension=256)
    vectors = embedder.embed_documents([chunk.embedding_text for chunk in chunks])
    return Retriever(chunks, vectors, embedder, dense_k=3, sparse_k=3)


def test_tokenizer_and_bm25_prefer_exact_identifier() -> None:
    tokens = tokenize("QW-4291 错误码")
    assert "4291" in tokens
    assert "错误" in tokens and "误码" in tokens
    docs = [tokenize("年假十天"), tokenize("错误码 QW-4291 限流")]
    index = BM25Index(docs)
    scores = index.scores(tokenize("QW-4291"))
    assert scores[1] > scores[0]


def test_sparse_dense_and_hybrid_return_expected_sources() -> None:
    retriever = _build_retriever()
    sparse_hit = retriever.search("QW-4291", mode="sparse", top_k=1)[0]
    assert sparse_hit.chunk.source == "api.md"

    dense_hit = retriever.search("年假有几天", mode="dense", top_k=1)[0]
    assert dense_hit.chunk.source == "leave.md"

    hybrid_hits = retriever.search("密码至少多少位", mode="hybrid", top_k=2)
    assert hybrid_hits[0].chunk.source == "security.md"
    assert hybrid_hits[0].rrf_score is not None and hybrid_hits[0].rrf_score > 0
    assert hybrid_hits[0].dense_score is not None
    assert hybrid_hits[0].sparse_score is not None


def test_empty_query_and_invalid_mode() -> None:
    retriever = _build_retriever()
    assert retriever.search("", top_k=3) == []
    with pytest.raises(ValueError):
        retriever.search("年假", mode="magic")
    with pytest.raises(ValueError):
        retriever.search("年假", top_k=0)


def test_identity_reranker_is_stable() -> None:
    retriever = _build_retriever()
    hits = retriever.search("年假", top_k=3)
    reranked = IdentityReranker().rerank("年假", hits, top_k=2)
    assert len(reranked) == 2
    assert reranked[0].score >= reranked[1].score
