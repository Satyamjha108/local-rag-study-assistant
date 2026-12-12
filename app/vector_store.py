"""Hybrid vector + BM25 store with Reciprocal Rank Fusion (RRF) and metadata filtering."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from rank_bm25 import BM25Plus

from app.chunker import TextChunk
from app.embeddings import Embedder

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk with hybrid, dense, and BM25 scores."""

    chunk: TextChunk
    score: float
    dense_score: float = 0.0
    bm25_score: float = 0.0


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
    """Hybrid store combining dense vector similarity and BM25 keyword scoring."""

    def __init__(self, embedder: Embedder, rrf_k: int = 60) -> None:
        self.embedder = embedder
        self.rrf_k = rrf_k
        self._records: list[tuple[TextChunk, list[float]]] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Plus | None = None

    def add_chunks(self, chunks: list[TextChunk]) -> int:
        for chunk in chunks:
            vector = self.embedder.embed(chunk.text)
            self._records.append((chunk, vector))
            self._tokenized_corpus.append(_tokenize(chunk.text))
        if self._tokenized_corpus:
            self._bm25 = BM25Plus(self._tokenized_corpus)
        return len(chunks)

    def _matches_filter(
        self,
        chunk: TextChunk,
        filter_doc_id: str | None,
        filter_source: str | None,
    ) -> bool:
        if filter_doc_id and chunk.doc_id != filter_doc_id:
            return False
        return not (filter_source and chunk.source != filter_source)

    def search(
        self,
        query: str,
        top_k: int = 4,
        mode: str = "hybrid",
        filter_doc_id: str | None = None,
        filter_source: str | None = None,
    ) -> list[SearchResult]:
        if not query.strip() or not self._records or top_k <= 0:
            return []

        eligible = [
            i
            for i, (chunk, _) in enumerate(self._records)
            if self._matches_filter(chunk, filter_doc_id, filter_source)
        ]
        if not eligible:
            return []

        n = len(self._records)
        q_vec = self.embedder.embed(query)
        dense_scores = [cosine_similarity(q_vec, vec) for _, vec in self._records]

        q_tokens = _tokenize(query)
        if self._bm25 is not None and q_tokens:
            raw_bm25 = self._bm25.get_scores(q_tokens)
            bm25_scores = [float(s) for s in raw_bm25]
        else:
            bm25_scores = [0.0] * n

        if mode == "dense":
            indices = sorted(eligible, key=lambda i: dense_scores[i], reverse=True)
            return [
                SearchResult(
                    chunk=self._records[i][0],
                    score=dense_scores[i],
                    dense_score=dense_scores[i],
                    bm25_score=bm25_scores[i],
                )
                for i in indices[:top_k]
            ]

        if mode == "bm25":
            indices = sorted(eligible, key=lambda i: bm25_scores[i], reverse=True)
            return [
                SearchResult(
                    chunk=self._records[i][0],
                    score=bm25_scores[i],
                    dense_score=dense_scores[i],
                    bm25_score=bm25_scores[i],
                )
                for i in indices[:top_k]
            ]

        # Hybrid: Reciprocal Rank Fusion (RRF) over dense & BM25 rankings
        dense_order = sorted(eligible, key=lambda i: dense_scores[i], reverse=True)
        bm25_order = sorted(eligible, key=lambda i: bm25_scores[i], reverse=True)

        dense_rank = {idx: rank + 1 for rank, idx in enumerate(dense_order)}
        bm25_rank = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}

        rrf_scores = {
            i: (1.0 / (self.rrf_k + dense_rank[i])) + (1.0 / (self.rrf_k + bm25_rank[i]))
            for i in eligible
        }

        indices = sorted(eligible, key=lambda i: rrf_scores[i], reverse=True)
        return [
            SearchResult(
                chunk=self._records[i][0],
                score=rrf_scores[i],
                dense_score=dense_scores[i],
                bm25_score=bm25_scores[i],
            )
            for i in indices[:top_k]
        ]

    def list_documents(self) -> list[str]:
        return sorted({chunk.doc_id for chunk, _ in self._records})

    def list_sources(self) -> list[str]:
        return sorted({chunk.source for chunk, _ in self._records})

    def count(self) -> int:
        return len(self._records)
