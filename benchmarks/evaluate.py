"""Automated RAG evaluation benchmarks (Context Recall, Faithfulness, Latency)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import time

from app.chunker import chunk_text
from app.embeddings import HashingEmbedder
from app.rag import StudyRAGPipeline
from app.vector_store import VectorStore

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "with",
}
_WORD_RE = re.compile(r"[a-z0-9]+")

CORPUS: dict[str, str] = {
    "ml-optimization": (
        "Gradient descent updates model parameters in the opposite direction of the loss gradient. "
        "Adam optimizer combines momentum and RMSProp adaptive learning rates for faster convergence."
    ),
    "db-indexing": (
        "A B-Tree is a self-balancing search tree widely used in relational database indexing "
        "to support logarithmic-time lookups, range scans, and ordered traversals."
    ),
    "os-memory": (
        "Virtual memory maps virtual addresses to physical frames using page tables and a "
        "Translation Lookaside Buffer (TLB) to accelerate address translation."
    ),
    "rag-retrieval": (
        "Hybrid retrieval combines dense semantic embeddings with BM25 lexical keyword scoring "
        "via Reciprocal Rank Fusion (RRF) to improve recall on exact technical terms."
    ),
}

EVAL_QUERIES: list[tuple[str, str]] = [
    ("How does the Adam optimizer improve gradient descent?", "ml-optimization"),
    ("Why do databases use B-Tree indexes?", "db-indexing"),
    ("What role does the TLB play in virtual memory?", "os-memory"),
    ("How does Reciprocal Rank Fusion combine dense and BM25 retrieval?", "rag-retrieval"),
]


@dataclass(frozen=True)
class BenchmarkSummary:
    mode: str
    context_recall_at_k: float
    avg_faithfulness: float
    avg_latency_ms: float
    p95_latency_ms: float


def compute_faithfulness(answer: str, contexts: list[str]) -> float:
    """Fraction of non-stopword answer tokens grounded in retrieved contexts."""
    ans_tokens = [t for t in _WORD_RE.findall(answer.lower()) if t not in _STOPWORDS]
    if not ans_tokens:
        return 0.0
    ctx_vocab = {t for c in contexts for t in _WORD_RE.findall(c.lower())}
    grounded = sum(1 for t in ans_tokens if t in ctx_vocab)
    return grounded / len(ans_tokens)


def run_benchmark(top_k: int = 2) -> list[BenchmarkSummary]:
    """Run retrieval + generation benchmark across dense, bm25, and hybrid modes."""
    store = VectorStore(embedder=HashingEmbedder(dim=256))
    for doc_id, text in CORPUS.items():
        store.add_chunks(chunk_text(text, doc_id=doc_id, chunk_size=300, chunk_overlap=40))

    pipeline = StudyRAGPipeline(store=store)
    summaries: list[BenchmarkSummary] = []

    for mode in ("dense", "bm25", "hybrid"):
        recalls: list[float] = []
        faithfulness_scores: list[float] = []
        latencies: list[float] = []

        for question, expected_doc in EVAL_QUERIES:
            t0 = time.perf_counter()
            answer, results, _ = pipeline.answer(question, top_k=top_k, retrieval_mode=mode)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)

            retrieved_docs = {r.chunk.doc_id for r in results}
            recalls.append(1.0 if expected_doc in retrieved_docs else 0.0)
            faithfulness_scores.append(
                compute_faithfulness(answer, [r.chunk.text for r in results])
            )

        sorted_lat = sorted(latencies)
        p95_idx = max(0, min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat))))
        summaries.append(
            BenchmarkSummary(
                mode=mode,
                context_recall_at_k=round(sum(recalls) / len(recalls), 4),
                avg_faithfulness=round(sum(faithfulness_scores) / len(faithfulness_scores), 4),
                avg_latency_ms=round(sum(latencies) / len(latencies), 3),
                p95_latency_ms=round(sorted_lat[p95_idx], 3),
            )
        )

    return summaries


def main() -> None:
    results = run_benchmark()
    out_dir = Path(__file__).resolve().parent
    (out_dir / "results.json").write_text(
        json.dumps([asdict(r) for r in results], indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# RAG Retrieval & Faithfulness Benchmarks",
        "",
        "| Mode | Context Recall@2 | Avg Faithfulness | Avg Latency (ms) | P95 Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r.mode}` | {r.context_recall_at_k:.2f} | {r.avg_faithfulness:.2f} | "
            f"{r.avg_latency_ms:.3f} | {r.p95_latency_ms:.3f} |"
        )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
