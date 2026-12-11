"""Local embedding providers (Ollama + deterministic offline fallback)."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import httpx

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    """Protocol for text embedding providers."""

    def embed(self, text: str) -> list[float]:
        """Return an L2-normalized embedding vector for text."""
        ...


class HashingEmbedder:
    """Zero-dependency deterministic feature-hashing embedder for local/offline use."""

    def __init__(self, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec

        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec


class OllamaEmbedder:
    """Embedding client backed by a local Ollama server."""

    def __init__(self, base_url: str, model: str, timeout: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def embed(self, text: str) -> list[float]:
        resp = httpx.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.model, "prompt": text},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        embedding = resp.json()["embedding"]
        norm = math.sqrt(sum(v * v for v in embedding))
        return [v / norm for v in embedding] if norm > 0 else embedding
