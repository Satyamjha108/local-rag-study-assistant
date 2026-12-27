"""FastAPI entrypoint for the Local RAG Study Assistant."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.chunker import chunk_document_bytes, chunk_text
from app.config import settings
from app.embeddings import HashingEmbedder
from app.production_middleware import install_production_middleware
from app.rag import StudyRAGPipeline
from app.vector_store import VectorStore

app = FastAPI(
    title="Local RAG Study Assistant",
    version="0.3.0",
    description="Privacy-first hybrid (Dense + BM25) RAG API with grounded citations.",
)
install_production_middleware(app)

_store = VectorStore(embedder=HashingEmbedder(dim=256))
_pipeline = StudyRAGPipeline(store=_store)


class IngestRequest(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=120)
    content: str = Field(..., min_length=1)
    source: str = Field(default="notes.txt", max_length=120)
    page_number: int = Field(default=1, ge=1)
    chunk_size: int = Field(default=settings.chunk_size, ge=50, le=2000)
    chunk_overlap: int = Field(default=settings.chunk_overlap, ge=0, le=500)


class IngestResponse(BaseModel):
    doc_id: str
    source: str
    chunks_added: int
    total_chunks: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=settings.top_k, ge=1, le=20)
    retrieval_mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    filter_doc_id: str | None = Field(default=None, max_length=120)
    filter_source: str | None = Field(default=None, max_length=120)


class SourceCitation(BaseModel):
    doc_id: str
    source: str
    page_number: int
    chunk_index: int
    score: float
    dense_score: float
    bm25_score: float
    quoted_snippet: str
    excerpt: str


class LatencyInfo(BaseModel):
    retrieval_ms: float
    generation_ms: float
    total_ms: float


class QueryResponse(BaseModel):
    answer: str
    mode: str
    retrieval_mode: str
    latency_ms: LatencyInfo
    citations: list[SourceCitation]


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "documents": len(_store.list_documents()),
        "sources": _store.list_sources(),
        "chunks": _store.count(),
    }


@app.get("/documents")
def list_documents() -> dict[str, list[str]]:
    return {"documents": _store.list_documents(), "sources": _store.list_sources()}


@app.post("/ingest", response_model=IngestResponse)
def ingest(payload: IngestRequest) -> IngestResponse:
    if payload.chunk_overlap >= payload.chunk_size:
        raise HTTPException(status_code=400, detail="chunk_overlap must be smaller than chunk_size.")
    chunks = chunk_text(
        payload.content,
        doc_id=payload.doc_id,
        source=payload.source,
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
        page_number=payload.page_number,
    )
    if not chunks:
        raise HTTPException(status_code=400, detail="Document produced no non-empty chunks.")
    added = _store.add_chunks(chunks)
    return IngestResponse(
        doc_id=payload.doc_id,
        source=payload.source,
        chunks_added=added,
        total_chunks=_store.count(),
    )


@app.post("/ingest/file", response_model=IngestResponse)
async def ingest_file(
    file: Annotated[UploadFile, File(...)],
    doc_id: Annotated[str | None, Form()] = None,
    chunk_size: Annotated[int, Form()] = settings.chunk_size,
    chunk_overlap: Annotated[int, Form()] = settings.chunk_overlap,
) -> IngestResponse:
    if chunk_overlap >= chunk_size:
        raise HTTPException(status_code=400, detail="chunk_overlap must be smaller than chunk_size.")
    filename = file.filename or "upload.txt"
    data = await file.read()
    try:
        chunks = chunk_document_bytes(
            filename=filename,
            data=data,
            doc_id=doc_id,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not chunks:
        raise HTTPException(status_code=400, detail="Uploaded file produced no non-empty chunks.")
    added = _store.add_chunks(chunks)
    return IngestResponse(
        doc_id=chunks[0].doc_id,
        source=filename,
        chunks_added=added,
        total_chunks=_store.count(),
    )


@app.post("/query", response_model=QueryResponse)
def query(payload: QueryRequest) -> QueryResponse:
    answer, results, mode = _pipeline.answer(
        payload.question,
        top_k=payload.top_k,
        retrieval_mode=payload.retrieval_mode,
        filter_doc_id=payload.filter_doc_id,
        filter_source=payload.filter_source,
    )
    citations = [
        SourceCitation(
            doc_id=r.chunk.doc_id,
            source=r.chunk.source,
            page_number=r.chunk.page_number,
            chunk_index=r.chunk.chunk_index,
            score=round(r.score, 4),
            dense_score=round(r.dense_score, 4),
            bm25_score=round(r.bm25_score, 4),
            quoted_snippet=r.chunk.text[:240],
            excerpt=r.chunk.text,
        )
        for r in results
    ]
    lat = _pipeline.last_latency
    return QueryResponse(
        answer=answer,
        mode=mode,
        retrieval_mode=payload.retrieval_mode,
        latency_ms=LatencyInfo(
            retrieval_ms=lat.retrieval_ms,
            generation_ms=lat.generation_ms,
            total_ms=lat.total_ms,
        ),
        citations=citations,
    )
