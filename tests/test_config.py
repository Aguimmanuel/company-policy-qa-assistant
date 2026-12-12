from pathlib import Path

import pytest

from company_policy_qa_assistant.config import PROJECT_ROOT, Settings


def test_settings_defaults_and_relative_policy_path(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "GEMINI_API_KEY",
        "GENERATION_MODEL",
        "EMBEDDING_MODEL",
        "EMBEDDING_DIMENSIONS",
        "EMBEDDING_BATCH_SIZE",
        "GEMINI_TIMEOUT_MS",
        "PORT",
        "POLICY_DIR",
        "REQUEST_TIMEOUT_SECONDS",
        "BM25_CANDIDATES",
        "VECTOR_CANDIDATES",
        "CONTEXT_CHUNKS",
        "RRF_K",
    ):
        monkeypatch.delenv(name, raising=False)

    settings = Settings.from_env()

    assert settings.api_key is None
    assert settings.generation_model == "gemini-3.5-flash-lite"
    assert settings.embedding_model == "gemini-embedding-001"
    assert settings.embedding_dimensions == 3072
    assert settings.embedding_batch_size == 100
    assert settings.gemini_timeout_ms == 45_000
    assert settings.port == 8000
    assert settings.policy_dir == PROJECT_ROOT / "policies"
    assert settings.request_timeout_seconds == 55
    assert settings.bm25_candidates == 5
    assert settings.vector_candidates == 5
    assert settings.context_chunks == 5
    assert settings.rrf_k == 60


def test_settings_read_provider_values_from_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GENERATION_MODEL", "test-generation-model")
    monkeypatch.setenv("EMBEDDING_MODEL", "test-embedding-model")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "64")
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "7")
    monkeypatch.setenv("GEMINI_TIMEOUT_MS", "12000")
    monkeypatch.setenv("PORT", "8123")
    monkeypatch.setenv("POLICY_DIR", str(tmp_path))
    monkeypatch.setenv("REQUEST_TIMEOUT_SECONDS", "50")
    monkeypatch.setenv("BM25_CANDIDATES", "4")
    monkeypatch.setenv("VECTOR_CANDIDATES", "6")
    monkeypatch.setenv("CONTEXT_CHUNKS", "3")
    monkeypatch.setenv("RRF_K", "75")

    settings = Settings.from_env()

    assert settings.api_key == "test-key"
    assert settings.generation_model == "test-generation-model"
    assert settings.embedding_model == "test-embedding-model"
    assert settings.embedding_dimensions == 64
    assert settings.embedding_batch_size == 7
    assert settings.gemini_timeout_ms == 12000
    assert settings.port == 8123
    assert settings.policy_dir == tmp_path
    assert settings.request_timeout_seconds == 50
    assert settings.bm25_candidates == 4
    assert settings.vector_candidates == 6
    assert settings.context_chunks == 3
    assert settings.rrf_k == 75


def test_invalid_integer_setting_fails_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "many")

    with pytest.raises(ValueError, match="EMBEDDING_BATCH_SIZE must be an integer"):
        Settings.from_env()


def test_request_timeout_cannot_reach_contract_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REQUEST_TIMEOUT_SECONDS", "60")

    with pytest.raises(ValueError, match="60-second API contract limit"):
        Settings.from_env()
