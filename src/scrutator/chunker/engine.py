"""Adaptive multi-strategy chunking engine."""

from __future__ import annotations

import os

from scrutator.chunker import model_limit
from scrutator.chunker.metadata import detect_language, extract_frontmatter, extract_tags, extract_wikilinks
from scrutator.chunker.models import Chunk, ChunkMetadata, ChunkResult, SectionMeta
from scrutator.chunker.splitters import (
    MAX_EMBEDDING_INPUT_CHARS,
    PAGE_ANCHOR_RE,
    normalize_heading_path,
    semantic_split,
    split_by_headers,
    split_code,
)
from scrutator.chunker.tokenizer import token_count

# File extension to source type mapping
_TYPE_MAP: dict[str, str] = {
    ".md": "markdown",
    ".py": "python",
    ".ts": "typescript",
    ".js": "javascript",
    ".txt": "text",
}


def detect_type(source_path: str) -> str:
    """Detect source type from file extension."""
    _, ext = os.path.splitext(source_path)
    return _TYPE_MAP.get(ext.lower(), "text")


def _assign_page_ranges(chunks: list[Chunk]) -> None:
    """Track page_start / page_end across chunks using canonical and legacy page anchors."""
    current_page: int | None = None
    for chunk in chunks:
        matches = list(PAGE_ANCHOR_RE.finditer(chunk.content))
        if matches:
            pages = [int(m.group(1) or m.group(2)) for m in matches]
            prefix = chunk.content[: matches[0].start()].strip()
            page_start = pages[0] if current_page is None or not prefix else current_page
            page_end = pages[-1]
            current_page = pages[-1]
        else:
            page_start = current_page
            page_end = current_page
        chunk.metadata.page_start = page_start
        chunk.metadata.page_end = page_end


def chunk_document(
    content: str,
    source_path: str,
    source_type: str | None = None,
    max_tokens: int = 512,
    overlap_tokens: int = 50,
) -> ChunkResult:
    """Adaptive multi-strategy chunker (PRD Adaptive Chunking Strategy)."""
    file_type = source_type or detect_type(source_path)

    if file_type == "markdown":
        result = _chunk_markdown(content, source_path, max_tokens, overlap_tokens)
    elif file_type in ("python", "typescript", "javascript"):
        result = _chunk_code(content, source_path, file_type, max_tokens)
    elif token_count(content) <= max_tokens // 2 and len(content) <= MAX_EMBEDDING_INPUT_CHARS:
        result = _single_chunk(content, source_path, file_type)
    else:
        result = _chunk_sliding_window(content, source_path, file_type, max_tokens, overlap_tokens)

    if model_limit.enabled():
        result = _bound_to_model(result, source_path)
    _assign_page_ranges(result.chunks)
    return result


def _bound_to_model(result: ChunkResult, source_path: str) -> ChunkResult:
    """Cut every chunk that is longer than the model reads; a chunk that fits stays as it was.

    The first piece keeps the id of the chunk it came from, so children still point at their parent.
    """
    chunks: list[Chunk] = []
    for chunk in result.chunks:
        pieces = model_limit.split_to_model_limit(chunk.content)
        if len(pieces) == 1:
            chunks.append(chunk)
            continue
        for number, piece in enumerate(pieces):
            part = _make_chunk(
                piece,
                0,
                source_path,
                chunk.metadata.source_type,
                chunk.metadata.heading_hierarchy or None,
                chunk.metadata.frontmatter,
                chunk.parent_id,
            )
            if number == 0:
                part.id = chunk.id
            chunks.append(part)
    for index, chunk in enumerate(chunks):
        chunk.chunk_index = index
        chunk.metadata.model_tokens = model_limit.model_tokens(chunk.content)
        chunk.metadata.chunker = model_limit.chunker_id()
    return ChunkResult(chunks=chunks, strategy_used=result.strategy_used)


def _make_chunk(
    content: str,
    index: int,
    source_path: str,
    source_type: str,
    heading_hierarchy: list[str] | None = None,
    frontmatter: dict | None = None,
    parent_id: str | None = None,
) -> Chunk:
    """Create a Chunk with extracted metadata."""
    section = SectionMeta(**normalize_heading_path(heading_hierarchy)) if heading_hierarchy else None
    return Chunk(
        content=content,
        chunk_index=index,
        parent_id=parent_id,
        token_count=token_count(content),
        metadata=ChunkMetadata(
            source_path=source_path,
            source_type=source_type,
            heading_hierarchy=heading_hierarchy or [],
            frontmatter=frontmatter or {},
            wikilinks=extract_wikilinks(content),
            tags=extract_tags(content),
            language=detect_language(content),
            section=section,
        ),
    )


def _chunk_markdown(content: str, source_path: str, max_tokens: int, overlap_tokens: int) -> ChunkResult:
    """Chunk markdown using header-based splitting with adaptive sub-splitting."""
    frontmatter, body = extract_frontmatter(content)

    sections = split_by_headers(body)

    if not sections:
        # No headers — treat as plain text
        return _chunk_sliding_window(content, source_path, "markdown", max_tokens, overlap_tokens)

    chunks: list[Chunk] = []
    idx = 0

    for hierarchy, section_content in sections:
        section_tokens = token_count(section_content)

        if section_tokens <= max_tokens and len(section_content) <= MAX_EMBEDDING_INPUT_CHARS:
            # Fits in one chunk
            chunks.append(_make_chunk(section_content, idx, source_path, "markdown", hierarchy, frontmatter))
            idx += 1

        elif section_tokens <= max_tokens * 4:
            # Medium section — sliding window sub-split
            sub_chunks = semantic_split(section_content, max_tokens, overlap_tokens)
            for sub in sub_chunks:
                chunks.append(_make_chunk(sub, idx, source_path, "markdown", hierarchy, frontmatter))
                idx += 1

        else:
            # Giant section — parent-child hierarchy
            parent = _make_chunk(
                section_content[:200] + "...",
                idx,
                source_path,
                "markdown",
                hierarchy,
                frontmatter,
            )
            chunks.append(parent)
            idx += 1

            sub_chunks = semantic_split(section_content, max_tokens, overlap_tokens)
            for sub in sub_chunks:
                chunks.append(
                    _make_chunk(sub, idx, source_path, "markdown", hierarchy, frontmatter, parent_id=parent.id)
                )
                idx += 1

    return ChunkResult(chunks=chunks, strategy_used="markdown_headers")


def _chunk_code(content: str, source_path: str, file_type: str, max_tokens: int) -> ChunkResult:
    """Chunk source code by function/class boundaries."""
    code_chunks = split_code(content, max_tokens)
    chunks = [_make_chunk(c, i, source_path, file_type) for i, c in enumerate(code_chunks)]
    return ChunkResult(chunks=chunks, strategy_used="code_boundaries")


def _single_chunk(content: str, source_path: str, file_type: str) -> ChunkResult:
    """Short document — no chunking needed."""
    chunk = _make_chunk(content, 0, source_path, file_type)
    return ChunkResult(chunks=[chunk], strategy_used="single")


def _chunk_sliding_window(
    content: str, source_path: str, file_type: str, max_tokens: int, overlap_tokens: int
) -> ChunkResult:
    """Generic text — sliding window with overlap."""
    text_chunks = semantic_split(content, max_tokens, overlap_tokens)
    chunks = [_make_chunk(c, i, source_path, file_type) for i, c in enumerate(text_chunks)]
    return ChunkResult(chunks=chunks, strategy_used="sliding_window")
