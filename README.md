# Local RAG Study Assistant

A privacy-first **Hybrid Retrieval-Augmented Generation (RAG)** system built with **Python 3.11+**, **FastAPI**, **BM25 + Dense Embeddings (RRF)**, **Ollama**, and **Streamlit** for indexing and querying university lecture notes locally.

---

## Architecture Flow

```mermaid
flowchart LR
    A[Study Notes / .md / .txt] --> B[Overlapping Chunker]
    B --> C[Dense Vector Index]
    B --> D[BM25 Keyword Index]
    Q[User Question] --> E[Hybrid RRF Retriever]
    C --> E
    D --> E
    E --> F{Ollama Running?}
    F -- Yes --> G[Local LLM Generation]
    F -- No --> H[Extractive Citation Fallback]
    G --> I[FastAPI / Streamlit UI]
    H --> I
```

---

## Key Features

- **Hybrid Retrieval (Dense + BM25 RRF):** Combines cosine-similarity dense search with `rank-bm25` lexical scoring via Reciprocal Rank Fusion (`app/vector_store.py`).
- **Automated RAG Benchmarks:** Evaluates Context Recall@2, lexical faithfulness, and p95 latency across `dense`, `bm25`, and `hybrid` modes (`benchmarks/evaluate.py` → `benchmarks/report.md`).
- **Streamlit Web UI + FastAPI REST API:** Interactive Q&A interface (`ui/streamlit_app.py`) alongside `/ingest`, `/query`, `/documents`, and `/health` endpoints (`app/main.py`).
- **Quality Gates:** Configured with `ruff`, `mypy --strict`, and `pytest` in CI.

---

## Project Structure

```text
├── .github/workflows/
│   └── ci.yml             # ruff + mypy + pytest CI
├── app/
│   ├── __init__.py
│   ├── chunker.py         # Overlapping text chunker
│   ├── config.py          # Environment-backed runtime settings
│   ├── embeddings.py      # HashingEmbedder & OllamaEmbedder
│   ├── main.py            # FastAPI routes & Pydantic schemas
│   ├── rag.py             # Retrieval + Ollama synthesis pipeline
│   └── vector_store.py    # Hybrid Dense + BM25 RRF store
├── benchmarks/
│   ├── evaluate.py        # Context recall, faithfulness & latency suite
│   ├── report.md          # Generated benchmark comparison table
│   └── results.json       # Raw benchmark metrics
├── tests/
│   ├── test_api.py
│   ├── test_chunker.py
│   ├── test_hybrid_and_eval.py
│   └── test_vector_store.py
├── ui/
│   └── streamlit_app.py   # Interactive Streamlit Q&A app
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

# 1. Start FastAPI backend
uvicorn app.main:app --reload

# 2. (Optional) Start Streamlit UI
streamlit run ui/streamlit_app.py

# 3. Run RAG evaluation benchmarks
python -m benchmarks.evaluate

# 4. Run lint, type-check & tests
ruff check .
mypy app tests benchmarks
pytest -v
```

---

Crafted by **Satyam Kumar** ([@Satyamjha108](https://github.com/Satyamjha108)) · Released under the MIT License.
