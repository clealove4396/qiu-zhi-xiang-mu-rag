from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from qiuzhi_rag.api import create_app
from qiuzhi_rag.pipeline import PipelineOptions, RAGPipeline

SAMPLE_DOCS = Path(__file__).resolve().parents[1] / "data" / "sample_docs"


def _client() -> TestClient:
    pipeline = RAGPipeline.from_options(
        PipelineOptions(
            docs_dir=SAMPLE_DOCS,
            embedder="hash",
            embedder_dimension=512,
            generator="extractive",
            top_n=4,
        )
    )
    return TestClient(create_app(pipeline))


def test_health_and_home_page() -> None:
    client = _client()
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["chunks"] > 10

    page = client.get("/")
    assert page.status_code == 200
    assert "可引用的中文 RAG" in page.text


def test_ask_search_and_abstain_endpoints() -> None:
    client = _client()

    response = client.post("/ask", json={"question": "每周最多可以远程办公几天？"})
    assert response.status_code == 200
    data = response.json()
    assert data["abstained"] is False
    assert "2 天" in data["answer"]
    assert data["citations"][0]["source"] == "remote-work.md"

    search = client.post("/search", json={"question": "QW-4291", "top_k": 3})
    assert search.status_code == 200
    assert search.json()["hits"][0]["source"] == "api-handbook.md"

    abstain = client.post("/ask", json={"question": "番茄炒蛋要放多少盐？"})
    assert abstain.status_code == 200
    assert abstain.json()["abstained"] is True
    assert abstain.json()["citations"] == []


def test_validation_errors() -> None:
    client = _client()
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "年假", "mode": "bad"}).status_code == 422
    assert client.post("/search", json={"question": "年假", "top_k": 100}).status_code == 422
