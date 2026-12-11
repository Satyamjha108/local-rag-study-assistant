# Local RAG Study Assistant

A privacy-first **Retrieval-Augmented Generation (RAG)** REST API built with **Python 3.11+**, **FastAPI**, **Ollama**, and **Pytest** for indexing and querying university lecture notes locally.

---

## Key Features

- **Overlapping Word-Boundary Chunker:** Splits study notes into configurable overlapping chunks (`app/chunker.py`).
- **Offline + Ollama Embeddings:** Includes a zero-dependency deterministic feature-hashing embedder (`HashingEmbedder`) and an `OllamaEmbedder` (`nomic-embed-text`) for local LLM setups (`app/embeddings.py`).
- **Cosine Similarity Vector Store:** Fast in-memory vector search with source citation tracking (`app/vector_store.py`).
- **Graceful Ollama Synthesis + Extractive Fallback:** Calls local Ollama (`/api/generate`) when running and automatically falls back to extractive top-k citations when offline (`app/rag.py`).
- **FastAPI Endpoints:** Interactive OpenAPI docs at `/docs`, plus `/health`, `/documents`, `/ingest`, and `/query`.

---

## Project Structure

```text
├── .github/workflows/
│   └── ci.yml             # Pytest GitHub Actions pipeline
├── app/
│   ├── __init__.py
│   ├── chunker.py         # Overlapping text chunker
│   ├── config.py          # Environment-backed runtime settings
│   ├── embeddings.py      # HashingEmbedder & OllamaEmbedder
│   ├── main.py            # FastAPI routes & Pydantic schemas
│   ├── rag.py             # Retrieval + Ollama synthesis pipeline
│   └── vector_store.py    # Cosine similarity store
├── tests/
│   ├── test_api.py        # FastAPI TestClient integration tests
│   ├── test_chunker.py    # Chunker unit tests
│   └── test_vector_store.py
├── Dockerfile
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

---

## Local Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Start API server
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` to test `/ingest` and `/query` interactively.

### Run Tests

```bash
pytest -v
```

### Run with Docker

```bash
docker build -t local-rag-study-assistant .
docker run -p 8000:8000 local-rag-study-assistant
```

---

Crafted by **Satyam Kumar** ([@Satyamjha108](https://github.com/Satyamjha108)) · Released under the MIT License.
