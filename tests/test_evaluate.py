from __future__ import annotations

from pathlib import Path

from qiuzhi_rag.evaluate import evaluate_pipeline, load_dataset
from qiuzhi_rag.pipeline import PipelineOptions, RAGPipeline

ROOT = Path(__file__).resolve().parents[1]


def test_golden_set_and_offline_evaluation_shape() -> None:
    dataset = load_dataset(ROOT / "eval" / "golden_set.jsonl")
    assert len(dataset) == 19
    assert sum(item["answerable"] for item in dataset) == 15

    pipeline = RAGPipeline.from_options(
        PipelineOptions(
            docs_dir=ROOT / "data" / "sample_docs",
            embedder="hash",
            embedder_dimension=512,
            generator="extractive",
            top_n=4,
        )
    )
    metrics = evaluate_pipeline(pipeline, dataset, top_k=4)
    assert metrics["n_answerable"] == 15
    assert metrics["n_unanswerable"] == 4
    assert metrics["recall_at_k"] >= 0.8
    assert metrics["mrr_at_k"] > 0.5
    assert metrics["citation_rate"] == 1.0
    assert 0.0 <= metrics["decision_accuracy"] <= 1.0
