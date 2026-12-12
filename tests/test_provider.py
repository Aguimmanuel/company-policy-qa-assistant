from pathlib import Path
from types import SimpleNamespace

import pytest
from google import genai

from company_policy_qa_assistant.config import Settings
from company_policy_qa_assistant.prompting import PromptComponents
from company_policy_qa_assistant.provider import GeminiProvider


def make_settings(
    *,
    api_key: str | None = "test-key",
    dimensions: int = 3,
    batch_size: int = 2,
) -> Settings:
    return Settings(
        api_key=api_key,
        generation_model="gemini-3.5-flash-lite",
        embedding_model="gemini-embedding-001",
        embedding_dimensions=dimensions,
        embedding_batch_size=batch_size,
        gemini_timeout_ms=45_000,
        port=8000,
        policy_dir=Path("policies"),
        request_timeout_seconds=55,
    )


def test_embeddings_are_sent_in_configured_batches_and_kept_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    class FakeModels:
        def embed_content(self, **kwargs: object) -> object:
            calls.append(kwargs)
            contents = kwargs["contents"]
            assert isinstance(contents, list)
            embeddings = [
                SimpleNamespace(values=[float(index), 0.2, 0.3])
                for index, _ in enumerate(contents)
            ]
            return SimpleNamespace(embeddings=embeddings)

        def generate_content(self, **kwargs: object) -> object:
            raise AssertionError("generation was not requested")

    fake_client = SimpleNamespace(models=FakeModels())
    client_options: list[dict[str, object]] = []

    def make_client(**kwargs: object) -> object:
        client_options.append(kwargs)
        return fake_client

    monkeypatch.setattr(genai, "Client", make_client)
    provider = GeminiProvider(make_settings(batch_size=2))
    vectors = provider.embed_texts(
        ["first", "second", "third", "fourth", "fifth"],
        task_type="RETRIEVAL_DOCUMENT",
    )

    assert [call["contents"] for call in calls] == [
        ["first", "second"],
        ["third", "fourth"],
        ["fifth"],
    ]
    assert len(vectors) == 5
    assert vectors[0] == [0.0, 0.2, 0.3]
    assert vectors[2] == [0.0, 0.2, 0.3]
    assert calls[0]["model"] == "gemini-embedding-001"
    assert getattr(calls[0]["config"], "task_type") == "RETRIEVAL_DOCUMENT"
    assert getattr(calls[0]["config"], "output_dimensionality") == 3
    assert getattr(client_options[0]["http_options"], "timeout") == 45_000


def test_empty_embedding_input_does_not_call_embed_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embed_calls: list[dict[str, object]] = []

    class FakeModels:
        def embed_content(self, **kwargs: object) -> object:
            embed_calls.append(kwargs)
            raise AssertionError("the embed endpoint should not receive an empty input")

    fake_client = SimpleNamespace(models=FakeModels())
    monkeypatch.setattr(genai, "Client", lambda **kwargs: fake_client)
    provider = GeminiProvider(make_settings())

    assert provider.embed_texts([], task_type="RETRIEVAL_QUERY") == []
    assert embed_calls == []


def test_wrong_embedding_count_fails_without_returning_partial_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeModels:
        def embed_content(self, **kwargs: object) -> object:
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2, 0.3])])

    monkeypatch.setattr(genai, "Client", lambda **kwargs: SimpleNamespace(models=FakeModels()))
    provider = GeminiProvider(make_settings(batch_size=2))

    with pytest.raises(RuntimeError, match="unexpected number of embeddings"):
        provider.embed_texts(["first", "second"], task_type="RETRIEVAL_DOCUMENT")


def test_wrong_dimension_fails_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeModels:
        def embed_content(self, **kwargs: object) -> object:
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2])])

    monkeypatch.setattr(genai, "Client", lambda **kwargs: SimpleNamespace(models=FakeModels()))
    provider = GeminiProvider(make_settings())

    with pytest.raises(RuntimeError, match="Expected 3 dimensions, got 2"):
        provider.embed_texts(["text"], task_type="RETRIEVAL_QUERY")


def test_provider_generates_json_with_selected_model_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    class FakeModels:
        def embed_content(self, **kwargs: object) -> object:
            raise AssertionError("embedding was not requested")

        def generate_content(self, **kwargs: object) -> object:
            calls.append(kwargs)
            return SimpleNamespace(
                text='{"answered":false,"answer":"No evidence.","citations":[]}'
            )

    monkeypatch.setattr(genai, "Client", lambda **kwargs: SimpleNamespace(models=FakeModels()))
    provider = GeminiProvider(make_settings())

    prompt = PromptComponents("system rules", "user data", "output contract")
    result = provider.generate_json(prompt)

    assert result == '{"answered":false,"answer":"No evidence.","citations":[]}'
    assert calls[0]["model"] == "gemini-3.5-flash-lite"
    assert calls[0]["contents"] == "user data"
    assert getattr(calls[0]["config"], "system_instruction") == "system rules\n\noutput contract"
    assert getattr(calls[0]["config"], "response_mime_type") == "application/json"
    assert getattr(calls[0]["config"], "temperature") == 0.0
    assert getattr(calls[0]["config"], "max_output_tokens") == 1200


def test_provider_rejects_missing_api_key() -> None:
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiProvider(make_settings(api_key=None))
