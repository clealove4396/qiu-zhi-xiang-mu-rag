from __future__ import annotations

import json
from pathlib import Path

import pytest

from qiuzhi_rag.generator import LLMGenerator
from qiuzhi_rag.models import ABSTAIN_TEXT
from qiuzhi_rag.pipeline import PipelineOptions, RAGPipeline

SAMPLE_DOCS = Path(__file__).resolve().parents[1] / "data" / "sample_docs"


def _sample_pipeline(generator: str = "extractive", **kwargs) -> RAGPipeline:
    options = PipelineOptions(
        docs_dir=SAMPLE_DOCS,
        chunk_size=500,
        chunk_overlap=80,
        embedder="hash",
        embedder_dimension=512,
        generator=generator,
        mode="hybrid",
        top_n=4,
        **kwargs,
    )
    return RAGPipeline.from_options(options)


def test_extractive_answer_has_citation_and_fact() -> None:
    pipeline = _sample_pipeline()
    answer = pipeline.ask("正式员工入职满一年后有几天年假？")
    assert answer.abstained is False
    assert "10 天" in answer.answer
    assert "[1]" in answer.answer
    assert answer.citations
    assert any(c.source == "leave-policy.md" for c in answer.citations)
    payload = answer.to_dict()
    assert payload["abstained"] is False
    assert payload["citations"][0]["rank"] == 1


def test_unanswerable_question_abstains() -> None:
    pipeline = _sample_pipeline()
    for question in [
        "番茄炒蛋要放多少盐？",
        "公司食堂每天几点开始供应午餐？",
        "员工可以带宠物来办公室上班吗？",
    ]:
        answer = pipeline.ask(question)
        assert answer.abstained is True
        assert answer.citations == []
        assert ABSTAIN_TEXT.rstrip("。") in answer.answer


def test_empty_question_rejected() -> None:
    pipeline = _sample_pipeline()
    with pytest.raises(ValueError):
        pipeline.ask("   ")


def test_llm_generator_builds_grounded_request_and_parses_answer() -> None:
    captured = {}

    def fake_transport(url, headers, payload, timeout):
        captured.update(url=url, headers=headers, payload=payload, timeout=timeout)
        body = {"choices": [{"message": {"content": "年假为 10 天 [1]。"}}]}
        return json.dumps(body, ensure_ascii=False)

    pipeline = _sample_pipeline()
    hits = pipeline.retrieve("年假有几天？")
    generator = LLMGenerator(
        api_key="test-key",
        base_url="https://example.test/v1",
        transport=fake_transport,
    )
    text, abstained = generator.generate("年假有几天？", hits)

    assert text == "年假为 10 天 [1]。"
    assert abstained is False
    assert captured["url"] == "https://example.test/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert captured["payload"]["model"] == "deepseek-chat"
    messages = captured["payload"]["messages"]
    assert messages[0]["role"] == "system"
    assert "<context>" in messages[1]["content"]
    assert "年假" in messages[1]["content"]


def test_llm_generator_marks_refusal() -> None:
    def fake_transport(url, headers, payload, timeout):
        return json.dumps({"choices": [{"message": {"content": ABSTAIN_TEXT}}]})

    pipeline = _sample_pipeline()
    hits = pipeline.retrieve("年假有几天？")
    generator = LLMGenerator(api_key="test-key", transport=fake_transport)
    _, abstained = generator.generate("番茄炒蛋怎么做？", hits)
    assert abstained is True


def test_llm_generator_rejects_bad_response() -> None:
    from qiuzhi_rag.generator import GenerationError

    def fake_transport(url, headers, payload, timeout):
        return "not-json"

    pipeline = _sample_pipeline()
    hits = pipeline.retrieve("年假有几天？")
    generator = LLMGenerator(api_key="test-key", transport=fake_transport)
    with pytest.raises(GenerationError):
        generator.generate("年假有几天？", hits)
