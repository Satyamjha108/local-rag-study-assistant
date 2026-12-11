"""FastAPI entrypoint for the Local RAG Study Assistant."""

from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.chunker import chunk_text
from app.config import settings
from app.embeddings import HashingEmbedder
from app.rag import StudyRAGPipeline
from app.vector_store import VectorStore

app = FastAPI(
    title="Local RAG Study Assistant",
    version="0.2.0",
    description="Privacy-first hybrid (Dense + BM25) RAG API for study notes.",
)

_store = VectorStore(embedder=HashingEmbedder(dim=256))
_pipeline = StudyRAGPipeline(store=_store)


class IngestRequest(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=120)
    content: str = Field(..., min_length=1)
    source: str = Field(default="notes", max_length=120)


class IngestResponse(BaseModel):
    doc_id: str
    chunks_added: int
    total_chunks: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=settings.top_k, ge=1, le=20)
    retrieval_mode: Literal["hybrid", "dense", "bm25"] = "hybrid"


class SourceCitation(BaseModel):
    doc_id: str
    chunk_index: int
    score: float
    dense_score: float
    bm25_score: float
    excerpt: str


class QueryResponse(BaseModel):
    answer: str
    mode: str
    retrieval_mode: str
    citations: list[SourceCitation]


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "documents": len(_store.list_documents()),
        "chunks": _store.count(),
    }


@app.get("/documents")
def list_documents() -> dict[str, list[str]]:
    return {"documents": _store.list_documents()}


@app.post("/ingest", response_model=IngestResponse)
def ingest(payload: IngestRequest) -> IngestResponse:
    chunks = chunk_text(
        payload.content,
        doc_id=payload.doc_id,
        source=payload.source,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    if not chunks:
        raise HTTPException(status_code=400, detail="Document produced no non-empty chunks.")
    added = _store.add_chunks(chunks)
    return IngestResponse(
        doc_id=payload.doc_id,
        chunks_added=added,
        total_chunks=_store.count(),
    )


@app.post("/query", response_model=QueryResponse)
def query(payload: QueryRequest) -> QueryResponse:
    answer, results, mode = _pipeline.answer(
        payload.question,
        top_k=payload.top_k,
        retrieval_mode=payload.retrieval_mode,
    )
    citations = [
        SourceCitation(
            doc_id=r.chunk.doc_id,
            chunk_index=r.chunk.chunk_index,
            score=round(r.score, 4),
            dense_score=round(r.dense_score, 4),
            bm25_score=round(r.bm25_score, 4),
            excerpt=r.chunk.text,
        )
        for r in results
    ]
    return QueryResponse(
        answer=answer,
        mode=mode,
        retrieval_mode=payload.retrieval_mode,
        citations=citations,
    )
