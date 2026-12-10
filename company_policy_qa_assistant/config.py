from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _string_env(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip()


def _positive_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return value


@dataclass(frozen=True)
class Settings:
    api_key: str | None
    generation_model: str
    embedding_model: str
    embedding_dimensions: int
    embedding_batch_size: int
    gemini_timeout_ms: int
    port: int
    policy_dir: Path
    request_timeout_seconds: int
    bm25_candidates: int = 5
    vector_candidates: int = 5
    context_chunks: int = 5
    rrf_k: int = 60

    @classmethod
    def from_env(cls) -> Settings:
        """Read validated settings and resolve relative paths from the project root."""
        raw_api_key = os.getenv("GEMINI_API_KEY", "").strip()
        raw_policy_dir = Path(_string_env("POLICY_DIR", "policies"))
        policy_dir = (
            raw_policy_dir if raw_policy_dir.is_absolute() else PROJECT_ROOT / raw_policy_dir
        )
        port = _positive_int_env("PORT", 8000)
        if port > 65535:
            raise ValueError("PORT must be between 1 and 65535")

        request_timeout_seconds = _positive_int_env("REQUEST_TIMEOUT_SECONDS", 55)
        if request_timeout_seconds >= 60:
            raise ValueError(
                "REQUEST_TIMEOUT_SECONDS must be less than the 60-second API contract limit"
            )

        return cls(
            api_key=raw_api_key or None,
            generation_model=_string_env("GENERATION_MODEL", "gemini-3.5-flash-lite"),
            embedding_model=_string_env("EMBEDDING_MODEL", "gemini-embedding-001"),
            embedding_dimensions=_positive_int_env("EMBEDDING_DIMENSIONS", 3072),
            embedding_batch_size=_positive_int_env("EMBEDDING_BATCH_SIZE", 100),
            gemini_timeout_ms=_positive_int_env("GEMINI_TIMEOUT_MS", 45_000),
            port=port,
            policy_dir=policy_dir,
            request_timeout_seconds=request_timeout_seconds,
            bm25_candidates=_positive_int_env("BM25_CANDIDATES", 5),
            vector_candidates=_positive_int_env("VECTOR_CANDIDATES", 5),
            context_chunks=_positive_int_env("CONTEXT_CHUNKS", 5),
            rrf_k=_positive_int_env("RRF_K", 60),
        )
