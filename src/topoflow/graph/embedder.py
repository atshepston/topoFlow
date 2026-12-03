"""Semantic embedding via an OpenAI-compatible /v1/embeddings endpoint.

Optionally uses a local Qwen3 embedding model served via llama.cpp:
    llama-server -hf Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0 \
        -c 2048 --embedding --pooling last

When the endpoint is unreachable or not configured, falls back to the
deterministic hash embedding (see topoflow.graph.features.hash_content_embedding).
This keeps the pipeline runnable without an external service.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_EMBED_DIM = 64  # re-exported here to avoid circular import


@dataclass
class EmbeddingConfig:
    """Configuration for the semantic embedding endpoint.

    api_base: OpenAI-compatible embeddings base, supplied by local configuration.
              When empty, the hash fallback is always used.
    model: model name for the endpoint (e.g. Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0).
    dim: output dimension (Qwen3-0.6B produces 1024; we truncate/pad to dim).
    """

    api_base: str = ""
    model: str = "Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0"
    dim: int = DEFAULT_EMBED_DIM
    timeout: float = 10.0
    strict: bool = False


class SemanticEmbedder:
    """Embeds text via an OpenAI-compatible endpoint, with hash fallback.

    Caches per-text embeddings. If the endpoint is unreachable, all calls
    fall back to the deterministic hash embedding (so the pipeline never
    breaks due to a missing service).
    """

    def __init__(self, config: EmbeddingConfig | None = None):
        self.config = config or EmbeddingConfig()
        self._cache: dict[str, np.ndarray] = {}
        self._available: bool | None = None  # None = unknown, True/False = tested

    def embed(self, text: str) -> np.ndarray:
        """Embed text, returning a (dim,) L2-normalized vector.

        Uses the endpoint if available; otherwise falls back to hash.
        """
        if text in self._cache:
            return self._cache[text]
        if self.config.api_base and self._endpoint_available():
            vec = self._embed_remote(text)
            if vec is not None:
                self._cache[text] = vec
                return vec
        if self.config.strict and self.config.api_base:
            raise RuntimeError("Semantic embedding unavailable; refusing to mix feature modes")
        # Fallback: deterministic hash embedding
        from topoflow.graph.features import hash_content_embedding

        vec = hash_content_embedding(text, self.config.dim)
        self._cache[text] = vec
        return vec

    def _endpoint_available(self) -> bool:
        """Check (once) whether the endpoint is reachable."""
        if self._available is not None:
            return self._available
        try:
            import requests

            r = requests.post(
                f"{self.config.api_base.rstrip('/')}/embeddings",
                json={"model": self.config.model, "input": "ping"},
                timeout=self.config.timeout,
            )
            self._available = r.status_code == 200
        except Exception:
            self._available = False
        return self._available

    def _embed_remote(self, text: str) -> np.ndarray | None:
        """Embed text via the endpoint. Returns None on failure."""
        try:
            import requests

            r = requests.post(
                f"{self.config.api_base.rstrip('/')}/embeddings",
                json={"model": self.config.model, "input": text},
                timeout=self.config.timeout,
            )
            if r.status_code != 200:
                return None
            emb = r.json()["data"][0]["embedding"]
            vec = np.array(emb, dtype=np.float32)
            # Truncate/pad to target dim
            if len(vec) > self.config.dim:
                vec = vec[: self.config.dim]
            elif len(vec) < self.config.dim:
                vec = np.pad(vec, (0, self.config.dim - len(vec)))
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            return vec
        except Exception:
            return None


def get_embedder(config: EmbeddingConfig | None = None) -> SemanticEmbedder:
    """Factory for a SemanticEmbedder."""
    return SemanticEmbedder(config)
