import pytest

from app.chunker import chunk_text


def test_chunk_text_splits_long_document() -> None:
    text = " ".join(f"word{i}" for i in range(120))
    chunks = chunk_text(text, doc_id="ml-notes", chunk_size=120, chunk_overlap=20)
    assert len(chunks) >= 3
    assert all(c.doc_id == "ml-notes" for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_chunk_text_handles_empty_input() -> None:
    assert chunk_text("   \n\t  ", doc_id="empty") == []


def test_chunk_text_validates_bounds() -> None:
    with pytest.raises(ValueError):
        chunk_text("hello", doc_id="x", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("hello", doc_id="x", chunk_size=50, chunk_overlap=50)
