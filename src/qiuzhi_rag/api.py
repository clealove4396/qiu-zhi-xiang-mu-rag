from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .generator import GenerationError
from .pipeline import RAGPipeline


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=10)
    mode: str | None = Field(default=None, pattern="^(dense|sparse|hybrid)$")


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: str | None = Field(default=None, pattern="^(dense|sparse|hybrid)$")


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    app = FastAPI(
        title="qiu-zhi-xiang-mu-rag",
        description="求职向中文 RAG 演示 API：混合检索、引用、拒答、可评测。",
        version=__version__,
    )
    rag = pipeline or RAGPipeline.from_env()
    app.state.pipeline = rag

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "version": __version__,
            "chunks": len(rag.chunks),
            "embedder": rag.embedder.name,
            "generator": rag.generator.name,
            "reranker": rag.reranker.name if rag.reranker else "none",
        }

    @app.post("/ask")
    def ask(request: AskRequest) -> dict:
        try:
            answer = rag.ask(
                request.question,
                mode=request.mode or rag.mode,
                top_k=request.top_k or rag.top_n,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except GenerationError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return answer.to_dict()

    @app.post("/search")
    def search(request: SearchRequest) -> JSONResponse:
        try:
            hits = rag.retrieve(
                request.question,
                mode=request.mode or rag.mode,
                top_k=request.top_k,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(
            {"hits": [hit.to_dict(rank=rank) for rank, hit in enumerate(hits, start=1)]}
        )

    static_dir = Path(__file__).parent / "static"
    app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="ui")
    return app
