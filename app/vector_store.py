"""Lightweight in-memory cosine-similarity vector store."""

from __future__ import annotations

from dataclasses import dataclass
import math

from app.chunker import TextChunk
from app.embeddings import Embedder


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk with its similarity score."""

    chunk: TextChunk
    score: float


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class VectorStore:
    """Stores embedded text chunks and retrieves top-k matches."""

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self._records: list[tuple[TextChunk, list[float]]] = []

    def add_chunks(self, chunks: list[TextChunk]) -> int:
        for chunk in chunks:
            vector = self.embedder.embed(chunk.text)
            self._records.append((chunk, vector))
        return len(chunks)

    def search(self, query: str, top_k: int = 4) -> list[SearchResult]:
        if not query.strip() or not self._records or top_k <= 0:
            return []
        q_vec = self.embedder.embed(query)
        scored = [
            SearchResult(chunk=chunk, score=cosine_similarity(q_vec, vec))
            for chunk, vec in self._records
        ]
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def list_documents(self) -> list[str]:
        return sorted({chunk.doc_id for chunk, _ in self._records})

    def count(self) -> int:
        return len(self._records)
