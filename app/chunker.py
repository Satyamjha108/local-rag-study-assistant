"""Text chunking and multi-format document parsing utilities."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class TextChunk:
    """A contiguous slice of a source document with provenance metadata."""

    doc_id: str
    chunk_index: int
    text: str
    source: str = "manual"
    page_number: int = 1
    file_type: str = "text"


def parse_document_bytes(filename: str, data: bytes) -> tuple[str, list[tuple[int, str]]]:
    """Parse .pdf, .md, or .txt bytes into (file_type, [(page_number, text), ...])."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        pages: list[tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((idx, text))
        return "pdf", pages

    if suffix in {".md", ".markdown"}:
        return "markdown", [(1, data.decode("utf-8", errors="replace"))]

    if suffix == ".txt":
        return "text", [(1, data.decode("utf-8", errors="replace"))]

    raise ValueError(f"Unsupported file format '{suffix}'. Supported: .pdf, .md, .txt")


def chunk_text(
    text: str,
    doc_id: str,
    source: str = "manual",
    chunk_size: int = 400,
    chunk_overlap: int = 60,
    page_number: int = 1,
    file_type: str = "text",
    start_index: int = 0,
) -> list[TextChunk]:
    """Split text into overlapping word-boundary-aware chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size)")

    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[TextChunk] = []
    start = 0
    idx = start_index
    n = len(cleaned)

    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            space_idx = cleaned.rfind(" ", start, end)
            if space_idx > start + (chunk_size // 2):
                end = space_idx

        segment = cleaned[start:end].strip()
        if segment:
            chunks.append(
                TextChunk(
                    doc_id=doc_id,
                    chunk_index=idx,
                    text=segment,
                    source=source,
                    page_number=page_number,
                    file_type=file_type,
                )
            )
            idx += 1

        if end >= n:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def chunk_document_bytes(
    filename: str,
    data: bytes,
    doc_id: str | None = None,
    chunk_size: int = 400,
    chunk_overlap: int = 60,
) -> list[TextChunk]:
    """Parse and chunk a .pdf, .md, or .txt file preserving page numbers."""
    file_type, pages = parse_document_bytes(filename, data)
    resolved_doc_id = (doc_id or Path(filename).stem).strip() or "document"
    all_chunks: list[TextChunk] = []
    next_idx = 0
    for page_num, page_text in pages:
        page_chunks = chunk_text(
            page_text,
            doc_id=resolved_doc_id,
            source=filename,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            page_number=page_num,
            file_type=file_type,
            start_index=next_idx,
        )
        all_chunks.extend(page_chunks)
        next_idx += len(page_chunks)
    return all_chunks
