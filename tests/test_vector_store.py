from app.chunker import TextChunk
from app.embeddings import HashingEmbedder
from app.vector_store import VectorStore, cosine_similarity


def test_cosine_similarity_identical_vectors() -> None:
    assert round(cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 6) == 1.0


def test_vector_store_retrieves_relevant_chunk() -> None:
    store = VectorStore(embedder=HashingEmbedder(dim=128))
    store.add_chunks(
        [
            TextChunk(doc_id="os", chunk_index=0, text="Virtual memory uses page tables and TLB."),
            TextChunk(doc_id="ml", chunk_index=0, text="Gradient descent minimizes loss functions."),
        ]
    )
    results = store.search("How does gradient descent optimize loss?", top_k=1)
    assert len(results) == 1
    assert results[0].chunk.doc_id == "ml"
    assert store.list_documents() == ["ml", "os"]
