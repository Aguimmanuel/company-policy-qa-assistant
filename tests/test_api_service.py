import asyncio
import json
from pathlib import Path

from httpx2 import ASGITransport, AsyncClient

import company_policy_qa_assistant.app as app_module
from company_policy_qa_assistant.config import Settings
from company_policy_qa_assistant.prompting import PromptComponents


def make_settings(policy_dir: Path) -> Settings:
    return Settings(
        api_key="test-key",
        generation_model="test-generation",
        embedding_model="test-embedding",
        embedding_dimensions=2,
        embedding_batch_size=10,
        gemini_timeout_ms=1000,
        port=8000,
        policy_dir=policy_dir,
        request_timeout_seconds=55,
        bm25_candidates=2,
        vector_candidates=2,
        context_chunks=1,
        rrf_k=60,
    )


def test_api_integrates_policy_loading_retrieval_and_grounded_answer(
    tmp_path: Path,
    monkeypatch,
) -> None:
    (tmp_path / "01_annual_leave_policy.md").write_text(
        "## 1. Entitlement\nEmployees receive **20 working days** of annual leave.",
        encoding="utf-8",
    )
    class OfflineProvider:
        def __init__(self, settings: Settings) -> None:
            self.embedding_calls: list[tuple[list[str], str]] = []
            self.generation_calls = 0
            provider_instances.append(self)

        def embed_texts(self, texts: list[str], *, task_type: str) -> list[list[float]]:
            self.embedding_calls.append((texts, task_type))
            return [[1.0, 0.0] for _ in texts]

        def generate_json(self, prompt: PromptComponents) -> str:
            self.generation_calls += 1
            return json.dumps(
                {
                    "answered": True,
                    "answer": "Employees receive 20 working days of annual leave.",
                    "citations": [
                        {
                            "doc_id": "01_annual_leave_policy",
                            "section": "1",
                            "quote": "20 working days",
                        }
                    ],
                }
            )

    provider_instances: list[OfflineProvider] = []
    monkeypatch.setattr(app_module, "GeminiProvider", OfflineProvider)
    app = app_module.create_app(settings=make_settings(tmp_path))

    async def make_requests() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            first = await client.post(
                "/ask",
                json={"question": "How much annual leave do employees receive?"},
            )
            second = await client.post(
                "/ask",
                json={"question": "How much annual leave do employees receive?"},
            )

        assert first.status_code == 200
        assert first.json()["answered"] is True
        assert first.json()["citations"] == [
            {
                "doc_id": "01_annual_leave_policy",
                "section": "1",
                "quote": "20 working days",
            }
        ]
        assert second.status_code == 200

    asyncio.run(make_requests())

    assert len(provider_instances) == 1
    provider = provider_instances[0]
    assert provider.embedding_calls[0][1] == "RETRIEVAL_DOCUMENT"
    assert [task for _, task in provider.embedding_calls].count("RETRIEVAL_QUERY") == 2
    assert provider.generation_calls == 2
