"""Streamlit web UI for Local RAG Study Assistant."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from app.chunker import chunk_document_bytes, chunk_text
from app.embeddings import HashingEmbedder
from app.rag import StudyRAGPipeline
from app.vector_store import VectorStore

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_notes"

st.set_page_config(page_title="Local RAG Study Assistant", page_icon="📚", layout="wide")

if "store" not in st.session_state:
    st.session_state.store = VectorStore(embedder=HashingEmbedder(dim=256))
    st.session_state.pipeline = StudyRAGPipeline(store=st.session_state.store)

store: VectorStore = st.session_state.store
pipeline: StudyRAGPipeline = st.session_state.pipeline

st.title("📚 Local RAG Study Assistant")
st.caption(
    "Privacy-first Hybrid Retrieval (Dense + BM25 RRF) with Grounded Citations & Latency Breakdown"
)

with st.sidebar:
    st.header("1. Ingest Study Notes")
    if st.button("Load Sample Notes (30s Demo)", use_container_width=True):
        if SAMPLE_DIR.exists():
            total_added = 0
            for sample_file in sorted(SAMPLE_DIR.iterdir()):
                if sample_file.suffix.lower() in {".pdf", ".md", ".txt"}:
                    chunks = chunk_document_bytes(
                        filename=sample_file.name,
                        data=sample_file.read_bytes(),
                        doc_id=sample_file.stem,
                    )
                    total_added += store.add_chunks(chunks)
            st.success(f"Loaded sample notes ({total_added} chunks indexed).")
        else:
            st.warning("Sample notes directory not found.")

    st.divider()
    doc_id = st.text_input("Document ID (optional)", value="")
    uploaded = st.file_uploader("Upload .pdf, .md, or .txt", type=["pdf", "md", "txt"])
    raw_text = st.text_area("Or paste notes here", height=140)
    chunk_size = st.slider("Chunk Size (chars)", min_value=150, max_value=1000, value=400, step=50)
    chunk_overlap = st.slider("Chunk Overlap (chars)", min_value=0, max_value=200, value=60, step=10)

    if st.button("Index Notes", type="primary", use_container_width=True):
        if uploaded is not None:
            chunks = chunk_document_bytes(
                filename=uploaded.name,
                data=uploaded.read(),
                doc_id=doc_id.strip() or None,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            added = store.add_chunks(chunks)
            st.success(f"Indexed {added} chunks from `{uploaded.name}`.")
        elif raw_text.strip():
            resolved_id = doc_id.strip() or "manual-notes"
            chunks = chunk_text(
                raw_text,
                doc_id=resolved_id,
                source=f"{resolved_id}.txt",
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            added = store.add_chunks(chunks)
            st.success(f"Indexed {added} chunks for `{resolved_id}`.")
        else:
            st.warning("Upload a file or paste text first.")

    st.divider()
    m1, m2 = st.columns(2)
    m1.metric("Documents", len(store.list_documents()))
    m2.metric("Chunks", store.count())

col1, col2, col3 = st.columns([3, 1, 1])
with col1:
    question = st.text_input(
        "Ask a question about your notes",
        placeholder="e.g., How does Reciprocal Rank Fusion combine Dense and BM25?",
    )
with col2:
    mode = st.selectbox("Retrieval Mode", ["hybrid", "dense", "bm25"])
with col3:
    doc_options = ["All Documents"] + store.list_documents()
    selected_doc = st.selectbox("Filter Document", doc_options)

top_k = st.slider("Top-K Context Chunks", min_value=1, max_value=10, value=4)

if st.button("Search & Answer", type="primary") and question.strip():
    filter_doc = None if selected_doc == "All Documents" else selected_doc
    answer, results, backend_mode = pipeline.answer(
        question,
        top_k=top_k,
        retrieval_mode=mode,
        filter_doc_id=filter_doc,
    )
    lat = pipeline.last_latency

    l1, l2, l3, l4 = st.columns(4)
    l1.metric("Backend", backend_mode)
    l2.metric("Retrieval", f"{lat.retrieval_ms:.2f} ms")
    l3.metric("Generation", f"{lat.generation_ms:.2f} ms")
    l4.metric("Total Latency", f"{lat.total_ms:.2f} ms")

    st.subheader("Grounded Answer")
    st.write(answer)

    st.subheader("Source Citations")
    for idx, res in enumerate(results, start=1):
        with st.expander(
            f"[{idx}] {res.chunk.source} · Page {res.chunk.page_number} "
            f"(score={res.score:.4f}, dense={res.dense_score:.3f}, bm25={res.bm25_score:.3f})"
        ):
            st.markdown(f"**Document ID:** `{res.chunk.doc_id}` · **Chunk:** `#{res.chunk.chunk_index}`")
            st.info(res.chunk.text)
