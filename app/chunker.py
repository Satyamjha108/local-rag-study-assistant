"""Text chunking utilities for study notes and documents."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    """A contiguous slice of a source document."""

    doc_id: str
    chunk_index: int
    text: str
    source: str = "manual"


def chunk_text(
    text: str,
    doc_id: str,
    source: str = "manual",
    chunk_size: int = 400,
    chunk_overlap: int = 60,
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
    idx = 0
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
                )
            )
            idx += 1

        if end >= n:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks
