from benchmarks.evaluate import compute_faithfulness, run_benchmark
from app.chunker import TextChunk
from app.embeddings import HashingEmbedder
from app.vector_store import VectorStore


def test_hybrid_search_returns_scores_for_dense_and_bm25() -> None:
    store = VectorStore(embedder=HashingEmbedder(dim=128))
    store.add_chunks(
        [
            TextChunk(doc_id="a", chunk_index=0, text="BM25 keyword matching handles exact acronyms."),
            TextChunk(doc_id="b", chunk_index=0, text="Neural networks learn layered representations."),
        ]
    )
    results = store.search("exact acronyms BM25", top_k=2, mode="hybrid")
    assert len(results) == 2
    assert results[0].chunk.doc_id == "a"
    assert results[0].bm25_score > 0.0


def test_benchmark_runs_all_modes() -> None:
    summaries = run_benchmark(top_k=2)
    assert [s.mode for s in summaries] == ["dense", "bm25", "hybrid"]
    for s in summaries:
        assert 0.0 <= s.context_recall_at_k <= 1.0
        assert 0.0 <= s.avg_faithfulness <= 1.0
        assert s.avg_latency_ms >= 0.0


def test_faithfulness_score() -> None:
    score = compute_faithfulness("B-Tree supports fast indexing", ["A B-Tree supports fast indexing."])
    assert score == 1.0
