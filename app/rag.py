"""Retrieval-Augmented Generation (RAG) pipeline with grounded citations and latency tracking."""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx

from app.config import settings
from app.vector_store import SearchResult, VectorStore


@dataclass(frozen=True)
class LatencyBreakdown:
    """Per-stage latency measurements in milliseconds."""

    retrieval_ms: float
    generation_ms: float
    total_ms: float


class StudyRAGPipeline:
    """Retrieves relevant note chunks and synthesizes a grounded answer via Ollama."""

    def __init__(
        self,
        store: VectorStore,
        ollama_base_url: str = settings.ollama_base_url,
        chat_model: str = settings.ollama_chat_model,
    ) -> None:
        self.store = store
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.chat_model = chat_model
        self.last_latency = LatencyBreakdown(0.0, 0.0, 0.0)

    def build_prompt(self, question: str, contexts: list[SearchResult]) -> str:
        context_block = "\n\n".join(
            f"[{i + 1}] ({res.chunk.source}, p.{res.chunk.page_number}, "
            f"{res.chunk.doc_id}#{res.chunk.chunk_index}): {res.chunk.text}"
            for i, res in enumerate(contexts)
        )
        return (
            "You are a concise university study assistant. Answer the question using ONLY "
            "the provided study note excerpts and cite sources inline as [1], [2], etc.\n\n"
            f"Context:\n{context_block}\n\n"
            f"Question: {question}\nAnswer:"
        )

    def answer(
        self,
        question: str,
        top_k: int = settings.top_k,
        retrieval_mode: str = "hybrid",
        filter_doc_id: str | None = None,
        filter_source: str | None = None,
    ) -> tuple[str, list[SearchResult], str]:
        """Return (answer_text, retrieved_results, backend_mode)."""
        t0 = time.perf_counter()
        results = self.store.search(
            question,
            top_k=top_k,
            mode=retrieval_mode,
            filter_doc_id=filter_doc_id,
            filter_source=filter_source,
        )
        t_ret = time.perf_counter()

        if not results:
            total_ms = round((t_ret - t0) * 1000, 3)
            self.last_latency = LatencyBreakdown(total_ms, 0.0, total_ms)
            return (
                "No relevant study notes found. Ingest notes first using POST /ingest or /ingest/file.",
                [],
                "extractive",
            )

        prompt = self.build_prompt(question, results)
        t_gen_start = time.perf_counter()
        try:
            resp = httpx.post(
                f"{self.ollama_base_url}/api/generate",
                json={"model": self.chat_model, "prompt": prompt, "stream": False},
                timeout=8.0,
            )
            resp.raise_for_status()
            text = str(resp.json().get("response", "")).strip()
            if text:
                t_end = time.perf_counter()
                self.last_latency = LatencyBreakdown(
                    retrieval_ms=round((t_ret - t0) * 1000, 3),
                    generation_ms=round((t_end - t_gen_start) * 1000, 3),
                    total_ms=round((t_end - t0) * 1000, 3),
                )
                return text, results, "ollama"
        except httpx.HTTPError:
            pass

        grounded_snippets = [
            f"[{i + 1}] ({r.chunk.source}, p.{r.chunk.page_number}): \"{r.chunk.text}\""
            for i, r in enumerate(results[:2])
        ]
        summary = " ".join(grounded_snippets)
        t_end = time.perf_counter()
        self.last_latency = LatencyBreakdown(
            retrieval_ms=round((t_ret - t0) * 1000, 3),
            generation_ms=round((t_end - t_gen_start) * 1000, 3),
            total_ms=round((t_end - t0) * 1000, 3),
        )
        return summary, results, "extractive-fallback"
