from __future__ import annotations

import argparse
from collections.abc import Sequence

from .pipeline import PipelineOptions, RAGPipeline


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--docs", help="文档目录，覆盖 RAG_DOCS_DIR")
    parser.add_argument("--embedder", choices=["hash", "bge"], help="向量模型")
    parser.add_argument(
        "--reranker",
        choices=["none", "identity", "cross-encoder"],
        help="重排器",
    )
    parser.add_argument("--generator", choices=["extractive", "llm"], help="回答生成方式")
    parser.add_argument("--mode", choices=["dense", "sparse", "hybrid"], help="检索模式")
    parser.add_argument("--top-k", type=int, dest="top_k", help="最终召回/引用数量")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qiuzhi-rag",
        description="求职向中文 RAG 演示：可运行、可测试、可评测。",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ask_parser = subparsers.add_parser("ask", help="提问并输出带引用的回答")
    _add_common(ask_parser)
    ask_parser.add_argument("question")

    search_parser = subparsers.add_parser("search", help="只做检索，不调用生成器")
    _add_common(search_parser)
    search_parser.add_argument("question")

    serve_parser = subparsers.add_parser("serve", help="启动 FastAPI 与内置网页")
    _add_common(serve_parser)
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    return parser


def _options_from_args(args: argparse.Namespace) -> PipelineOptions:
    options = PipelineOptions.from_env()
    if getattr(args, "docs", None):
        options.docs_dir = options.docs_dir.__class__(args.docs)
    if getattr(args, "embedder", None):
        options.embedder = args.embedder
    if getattr(args, "reranker", None):
        options.reranker = args.reranker
    if getattr(args, "generator", None):
        options.generator = args.generator
    if getattr(args, "mode", None):
        options.mode = args.mode
    if getattr(args, "top_k", None):
        options.top_n = args.top_k
    return options


def _print_hits(hits) -> None:
    for rank, hit in enumerate(hits, start=1):
        print(
            f"[{rank}] score={hit.score:.4f} dense={hit.dense_score:.4f} "
            f"sparse={hit.sparse_score:.4f} source={hit.chunk.source} "
            f"heading={hit.chunk.heading or '正文'} chunk={hit.chunk.index}"
        )
        snippet = hit.chunk.text.replace("\n", " ")[:180]
        print(f"    {snippet}")


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    options = _options_from_args(args)

    if args.command == "serve":
        import uvicorn

        from .api import create_app

        app = create_app(RAGPipeline.from_options(options))
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    pipeline = RAGPipeline.from_options(options)
    if args.command == "search":
        hits = pipeline.retrieve(args.question, mode=options.mode, top_k=options.top_n)
        if not hits:
            print("没有检索到结果。")
            return 0
        _print_hits(hits)
        return 0

    answer = pipeline.ask(args.question, mode=options.mode, top_k=options.top_n)
    print(answer.answer)
    if answer.citations:
        print("\n来源：")
        for citation in answer.citations:
            print(
                f"[{citation.rank}] {citation.source} > "
                f"{citation.heading or '正文'} (chunk {citation.chunk_index}, "
                f"score={citation.score:.4f})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
