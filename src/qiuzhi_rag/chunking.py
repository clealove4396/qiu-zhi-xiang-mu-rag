from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .models import Chunk

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf"}
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
BREAK_SEPARATORS = ("\n\n", "\n", "。", "！", "？", "；", ". ", "! ", "? ", "; ")


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.splitlines()]
    return "\n".join(lines).strip()


def _split_long(text: str, chunk_size: int, overlap: int) -> list[str]:
    """把长文本切成不超过 chunk_size 的窗口，尽量在句末/段末断开。"""

    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    n = len(text)
    start = 0
    while start < n:
        hard_end = min(start + chunk_size, n)
        end = hard_end
        if hard_end < n:
            search_from = start + int(chunk_size * 0.55)
            window = text[search_from:hard_end]
            best = -1
            for separator in BREAK_SEPARATORS:
                pos = window.rfind(separator)
                if pos != -1:
                    candidate = search_from + pos + len(separator)
                    best = max(best, candidate)
            if best > start:
                end = best

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(start + 1, end - overlap)
    return chunks


def parse_markdown_sections(text: str) -> list[tuple[str, str]]:
    """按 Markdown 标题拆分正文，返回 (标题路径, 正文)。忽略代码块里的 # 行。"""

    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    in_fence = False

    def flush() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            heading = " > ".join(title for _, title in stack)
            sections.append((heading, body))

    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            current_lines.append(line)
            continue

        match = None if in_fence else HEADING_RE.match(line)
        if match:
            flush()
            current_lines = []
            level = len(match.group(1))
            title = match.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
        else:
            current_lines.append(line)
    flush()
    return sections


def chunk_document(
    text: str,
    source: str,
    chunk_size: int = 500,
    overlap: int = 80,
    *,
    markdown: bool = True,
) -> list[Chunk]:
    """结构感知切块：先按标题拆，再对超长正文做带重叠的滑窗。"""

    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap 必须满足 0 <= overlap < chunk_size")

    cleaned = _clean_text(text)
    if not cleaned:
        return []

    sections = parse_markdown_sections(cleaned) if markdown else [("", cleaned)]
    chunks: list[Chunk] = []
    index = 0
    for heading, body in sections:
        for piece in _split_long(body, chunk_size, overlap):
            digest = hashlib.sha256(
                f"{source}|{index}|{heading}|{piece}".encode()
            ).hexdigest()[:16]
            chunks.append(
                Chunk(
                    chunk_id=digest,
                    source=source,
                    heading=heading,
                    index=index,
                    text=piece,
                )
            )
            index += 1
    return chunks


def _read_pdf_as_markdown(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - 依赖已在 pyproject 声明
        raise RuntimeError("读取 PDF 需要安装 pypdf") from exc

    reader = PdfReader(str(path))
    pages: list[str] = []
    for number, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if page_text:
            pages.append(f"## Page {number}\n{page_text}")
    return "\n\n".join(pages)


def load_chunks(docs_dir: str | Path, chunk_size: int = 500, overlap: int = 80) -> list[Chunk]:
    root = Path(docs_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"文档目录不存在：{root}")

    chunks: list[Chunk] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        source = path.relative_to(root).as_posix()
        if path.suffix.lower() == ".pdf":
            text = _read_pdf_as_markdown(path)
            markdown = True
        else:
            text = path.read_text(encoding="utf-8")
            markdown = path.suffix.lower() in {".md", ".markdown"}
        chunks.extend(
            chunk_document(text, source, chunk_size=chunk_size, overlap=overlap, markdown=markdown)
        )
    return chunks
