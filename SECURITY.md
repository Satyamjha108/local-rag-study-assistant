# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities in **Local RAG Study Assistant** privately through GitHub Security Advisories rather than opening a public issue. Include reproduction steps, affected endpoints, and impact details.

## Implemented Controls

- **HTTP Security Headers**: `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and `Permissions-Policy: camera=(), microphone=(), geolocation=()`.
- **Request Tracing**: `X-Request-ID` propagation and generation across HTTP responses and structured JSON logs.
- **Rate Limiting**: Per-IP sliding-window throttling configurable via `RATE_LIMIT_MAX` (default `120` requests/minute) returning HTTP `429` with `Retry-After`.
- **Safe Error Handling**: Unhandled exceptions return sanitized JSON (`{"error", "request_id"}`) without leaking stack traces.
- **Input Validation**: Strict Pydantic bounds on chunk sizes (`50..2000`), overlap (`0..500`), top-k (`1..20`), and retrieval mode (`hybrid`/`dense`/`bm25`).
- **Privacy-First Local Design**: Embeddings and retrieval run locally without sending study notes to third-party APIs.

## Out of Scope / Recommended for Production

- Add upload byte-size limits, PDF parsing timeouts, and authentication when deploying beyond a single-user local host.
- Use TLS termination and distributed rate limiting (Redis) for shared deployments.
