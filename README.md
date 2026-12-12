# Local RAG Study Assistant

A privacy-first **Hybrid Retrieval-Augmented Generation (RAG)** system built with **Python 3.11+**, **FastAPI**, **BM25 + Dense Embeddings (RRF)**, **Ollama**, and **Streamlit** for indexing and querying multi-format study notes locally with **grounded page-level citations**.

---

## Architecture Flow

![Architecture Diagram](assets/architecture.svg)

```mermaid
flowchart LR
    A[Study Notes .pdf / .md / .txt] --> B[Page-Aware Chunker]
    B --> C[Dense Vector Index]
    B --> D[BM25Plus Keyword Index]
    Q[User Question + Metadata Filter] --> E[Hybrid RRF Retriever]
    C --> E
    D --> E
    E --> F{Ollama Running?}
    F -- Yes --> G[Local LLM with Inline Citations]
    F -- No --> H[Grounded Extractive Fallback]
    G --> I[FastAPI / Streamlit UI + Latency Breakdown]
    H --> I
```

---

## Key Features

- **Grounded Source Citations:** Every answer returns exact `source` filename, `page_number`, `chunk_index`, and `quoted_snippet` to eliminate hallucinations.
- **Multi-Format Ingestion:** Upload `.pdf`, `.md`, and `.txt` study notes via `POST /ingest/file` or the Streamlit sidebar with configurable `chunk_size`, `chunk_overlap`, and `filter_doc_id` metadata filtering.
- **Hybrid Retrieval (Dense + BM25 RRF):** Combines cosine-similarity dense search with `rank-bm25` lexical scoring via Reciprocal Rank Fusion (`app/vector_store.py`).
- **30-Second Demo & Latency Breakdown:** Includes ready-to-index `data/sample_notes/` and displays `retrieval_ms`, `generation_ms`, and `total_ms` in both API responses and the Streamlit UI.
- **One-Command Docker Compose:** Spins up FastAPI (`:8000`) and Streamlit UI (`:8501`) via `docker compose up --build`.

---

## Reproducible Benchmarks

Run `python scripts/benchmark.py` to regenerate `benchmarks/results.json`:

![Benchmark Output](assets/demo_output.svg)

| Mode | Context Recall@K | Avg Faithfulness | Avg Latency (ms) | P95 Latency (ms) | Peak RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dense` | 1.000 | 0.8250 | 11.556 | 37.297 | 2.077 |
| `bm25` | 1.000 | 0.8241 | 2.874 | 2.972 | 2.077 |
| **`hybrid` (RRF)** | **1.000** | **0.8241** | **2.835** | **2.901** | **2.077** |

---

## Quickstart (30 Seconds)

```bash
# Option 1: Docker Compose (API + Streamlit UI)
docker compose up --build

# Option 2: Local Python
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Start FastAPI backend (:8000)
uvicorn app.main:app --reload

# Start Streamlit UI (:8501) and click "Load Sample Notes (30s Demo)"
streamlit run ui/streamlit_app.py

# Run reproducible benchmarks & quality gates
python scripts/benchmark.py
ruff check .
pytest -v
```

---

Crafted by **Satyam Kumar** ([@Satyamjha108](https://github.com/Satyamjha108)) · Released under the MIT License.
