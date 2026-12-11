"""Streamlit web UI for Local RAG Study Assistant."""

from __future__ import annotations

import streamlit as st

from app.chunker import chunk_text
from app.embeddings import HashingEmbedder
from app.rag import StudyRAGPipeline
from app.vector_store import VectorStore

st.set_page_config(page_title="Local RAG Study Assistant", page_icon="📚", layout="wide")

if "store" not in st.session_state:
    st.session_state.store = VectorStore(embedder=HashingEmbedder(dim=256))
    st.session_state.pipeline = StudyRAGPipeline(store=st.session_state.store)

store: VectorStore = st.session_state.store
pipeline: StudyRAGPipeline = st.session_state.pipeline

st.title("📚 Local RAG Study Assistant")
st.caption("Privacy-first Hybrid Retrieval (Dense + BM25 RRF) with Local Ollama / Extractive Fallback")

with st.sidebar:
    st.header("Ingest Study Notes")
    doc_id = st.text_input("Document ID", value="lecture-notes")
    uploaded = st.file_uploader("Upload .txt or .md", type=["txt", "md"])
    raw_text = st.text_area("Or paste notes here", height=180)

    if st.button("Index Notes", type="primary"):
        content = uploaded.read().decode("utf-8") if uploaded is not None else raw_text
        if content.strip():
            chunks = chunk_text(content, doc_id=doc_id.strip() or "notes")
            added = store.add_chunks(chunks)
            st.success(f"Indexed {added} chunks for `{doc_id}`.")
        else:
            st.warning("Provide text or upload a file first.")

    st.divider()
    st.metric("Indexed Documents", len(store.list_documents()))
    st.metric("Total Chunks", store.count())

col1, col2 = st.columns([3, 1])
with col1:
    question = st.text_input("Ask a question about your notes")
with col2:
    mode = st.selectbox("Retrieval Mode", ["hybrid", "dense", "bm25"])

top_k = st.slider("Top-K Context Chunks", min_value=1, max_value=10, value=4)

if st.button("Search & Answer") and question.strip():
    answer, results, backend_mode = pipeline.answer(question, top_k=top_k, retrieval_mode=mode)
    st.subheader(f"Answer (`{backend_mode}`)")
    st.write(answer)

    st.subheader("Source Citations")
    for idx, res in enumerate(results, start=1):
        with st.expander(
            f"[{idx}] {res.chunk.doc_id}#{res.chunk.chunk_index} "
            f"(score={res.score:.4f}, dense={res.dense_score:.3f}, bm25={res.bm25_score:.3f})"
        ):
            st.write(res.chunk.text)
