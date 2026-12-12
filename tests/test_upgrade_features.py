"""Tests for Phase 3 upgrades: multi-format ingestion, citations, metadata filtering, latency."""

from __future__ import annotations

import io

from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app.main import app


def _make_blank_or_text_pdf_bytes() -> bytes:
    """Create a minimal valid 1-page PDF with text using raw PDF operators."""
    # Build a minimal valid PDF with readable text so pypdf extracts it cleanly.
    stream = b"BT /F1 12 Tf 72 720 Td (Reciprocal Rank Fusion combines Dense and BM25.) Tj ET"
    pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        b"4 0 obj << /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n"
        + stream
        + b"\nendstream endobj\n"
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
        b"xref\n0 6\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"0000000115 00000 n \n"
        b"0000000241 00000 n \n"
        b"0000000360 00000 n \n"
        b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n430\n%%EOF\n"
    )
    return pdf


def test_ingest_file_md_and_pdf_with_citations_and_filtering() -> None:
    client = TestClient(app)

    md_resp = client.post(
        "/ingest/file",
        files={"file": ("ml_notes.md", b"# Bias\nRegularization reduces variance.", "text/markdown")},
        data={"doc_id": "ml-notes", "chunk_size": "200", "chunk_overlap": "20"},
    )
    assert md_resp.status_code == 200
    assert md_resp.json()["source"] == "ml_notes.md"

    pdf_bytes = _make_blank_or_text_pdf_bytes()
    # Ensure pypdf can parse our minimal PDF
    assert PdfWriter is not None
    pdf_resp = client.post(
        "/ingest/file",
        files={"file": ("rag_paper.pdf", pdf_bytes, "application/pdf")},
        data={"doc_id": "rag-paper"},
    )
    assert pdf_resp.status_code == 200
    assert pdf_resp.json()["chunks_added"] >= 1

    q_resp = client.post(
        "/query",
        json={
            "question": "What does Reciprocal Rank Fusion combine?",
            "retrieval_mode": "hybrid",
            "filter_doc_id": "rag-paper",
        },
    )
    assert q_resp.status_code == 200
    body = q_resp.json()
    assert body["latency_ms"]["total_ms"] >= 0.0
    assert len(body["citations"]) >= 1
    first = body["citations"][0]
    assert first["source"] == "rag_paper.pdf"
    assert first["page_number"] == 1
    assert "Reciprocal Rank Fusion" in first["quoted_snippet"]


def test_ingest_unsupported_extension_returns_400() -> None:
    client = TestClient(app)
    resp = client.post(
        "/ingest/file",
        files={"file": ("archive.zip", io.BytesIO(b"PK\x03\x04"), "application/zip")},
    )
    assert resp.status_code == 400
