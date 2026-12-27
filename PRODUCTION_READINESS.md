# Production Readiness

## Stack Summary

- **API**: FastAPI + Uvicorn + Pydantic (`app/main.py`)
- **RAG Pipeline**: `VectorStore` + `HashingEmbedder` + hybrid Dense/BM25 (`rank-bm25`) + PDF ingestion (`pypdf`)
- **UI**: Streamlit (`ui/streamlit_app.py`)
- **Container**: `Dockerfile` + `docker-compose.yml`
- **Tests & CI**: `ruff` + `mypy --strict` + `pytest` via `.github/workflows/ci.yml`

## Implemented

- Zero-dependency production middleware (`app/production_middleware.py`) wired via `install_production_middleware(app)`:
  - Security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`)
  - `X-Request-ID` propagation and generation
  - Structured JSON request logging (`timestamp`, `level`, `method`, `path`, `status`, `duration_ms`, `request_id`)
  - Rolling latency percentiles (`p50_ms`, `p95_ms`, `p99_ms`, `request_count`, `error_count`) exposed at `GET /metrics`
  - Per-IP sliding-window rate limiting (`RATE_LIMIT_MAX`, default `120`/min) returning HTTP `429` + `Retry-After`
  - Response compression via `GZipMiddleware(minimum_size=1024)`
  - Safe global exception handler returning `{error, request_id}`
- Production-readiness test suite in `tests/test_production_readiness.py`.
- Health endpoint at `GET /health` reporting document, source, and chunk counts.

## Planned for Scale

- Persistent vector database (Qdrant/Chroma/pgvector) replacing the in-memory store.
- Upload size quotas, background ingestion queues, and multi-tenant namespace isolation.
- Prometheus/OpenTelemetry export and distributed rate limiting (Redis).
