"""Retrieval-Augmented Generation (RAG) pipeline."""

from __future__ import annotations

import httpx

from app.config import settings
from app.vector_store import SearchResult, VectorStore


class StudyRAGPipeline:
    """Retrieves relevant note chunks and synthesizes an answer via Ollama."""

    def __init__(
        self,
        store: VectorStore,
        ollama_base_url: str = settings.ollama_base_url,
        chat_model: str = settings.ollama_chat_model,
    ) -> None:
        self.store = store
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.chat_model = chat_model

    def build_prompt(self, question: str, contexts: list[SearchResult]) -> str:
        context_block = "\n\n".join(
            f"[{i + 1}] ({res.chunk.doc_id}#{res.chunk.chunk_index}): {res.chunk.text}"
            for i, res in enumerate(contexts)
        )
        return (
            "You are a concise university study assistant. Answer the question using only "
            "the provided study note excerpts.\n\n"
            f"Context:\n{context_block}\n\n"
            f"Question: {question}\nAnswer:"
        )

    def answer(
        self,
        question: str,
        top_k: int = settings.top_k,
        retrieval_mode: str = "hybrid",
    ) -> tuple[str, list[SearchResult], str]:
        """Return (answer_text, retrieved_results, backend_mode)."""
        results = self.store.search(question, top_k=top_k, mode=retrieval_mode)
        if not results:
            return (
                "No relevant study notes found. Ingest notes first using POST /ingest.",
                [],
                "extractive",
            )

        prompt = self.build_prompt(question, results)
        try:
            resp = httpx.post(
                f"{self.ollama_base_url}/api/generate",
                json={"model": self.chat_model, "prompt": prompt, "stream": False},
                timeout=8.0,
            )
            resp.raise_for_status()
            text = str(resp.json().get("response", "")).strip()
            if text:
                return text, results, "ollama"
        except httpx.HTTPError:
            pass

        summary = " ".join(res.chunk.text for res in results[:2])
        return summary, results, "extractive-fallback"
