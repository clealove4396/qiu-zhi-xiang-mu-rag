from __future__ import annotations

import pytest

from qiuzhi_rag.chunking import chunk_document, parse_markdown_sections


def test_markdown_heading_path_is_preserved() -> None:
    text = "# 年假\n概览。\n\n## 申请\n提前两天。\n\n## 顺延\n可延至三月。\n"
    chunks = chunk_document(text, "leave.md", chunk_size=100, overlap=10)
    assert [chunk.heading for chunk in chunks] == ["年假", "年假 > 申请", "年假 > 顺延"]
    assert [chunk.text for chunk in chunks] == ["概览。", "提前两天。", "可延至三月。"]
    assert chunks[0].embedding_text == "年假\n概览。"
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)


def test_long_section_is_split_and_overlapped() -> None:
    long_text = "鲸鱼科技员工应当遵守信息安全管理规范。" * 20
    chunks = chunk_document(long_text, "rules.txt", chunk_size=80, overlap=15, markdown=False)
    assert len(chunks) > 2
    assert all(0 < len(chunk.text) <= 80 for chunk in chunks)
    assert chunks[0].text[-8:] in chunks[1].text
    assert all(not chunk.heading for chunk in chunks)


def test_code_fence_hashes_are_not_headings() -> None:
    text = "# 标题\n正文\n```bash\n# 这不是标题\n```\n"
    sections = parse_markdown_sections(text)
    assert len(sections) == 1
    assert sections[0][0] == "标题"
    assert "# 这不是标题" in sections[0][1]


def test_invalid_chunk_parameters_raise() -> None:
    with pytest.raises(ValueError):
        chunk_document("x", "a.md", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_document("x", "a.md", chunk_size=100, overlap=100)
    assert chunk_document("   \n", "empty.txt", markdown=False) == []
