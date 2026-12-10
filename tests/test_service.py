import json
from pathlib import Path

import pytest

from company_policy_qa_assistant.config import Settings
from company_policy_qa_assistant.models import PolicyChunk
from company_policy_qa_assistant.schemas import AskResponse
from company_policy_qa_assistant.service import REFUSAL_TEXT, ModelOutputError, PolicyQAService


class FakeProvider:
    def __init__(self, output: str, vectors: list[list[float]] | None = None) -> None:
        self.output = output
        self.vectors = [[1.0, 0.0]] if vectors is None else vectors
        self.embedding_calls: list[tuple[list[str], str]] = []
        self.prompts: list[object] = []

    def embed_texts(self, texts: list[str], *, task_type: str) -> list[list[float]]:
        self.embedding_calls.append((texts, task_type))
        return self.vectors

    def generate_json(self, prompt: object) -> str:
        self.prompts.append(prompt)
        return self.output


def make_settings() -> Settings:
    return Settings(
        api_key=None,
        generation_model="test-generation",
        embedding_model="test-embedding",
        embedding_dimensions=2,
        embedding_batch_size=10,
        gemini_timeout_ms=1000,
        port=8000,
        policy_dir=Path("policies"),
        request_timeout_seconds=55,
        bm25_candidates=2,
        vector_candidates=2,
        context_chunks=2,
        rrf_k=60,
    )


def make_chunk(
    *,
    doc_id: str = "01_annual_leave_policy",
    section: str = "3",
    text: str = "## 3. Entitlement\n- Employees receive **20 working days**.",
) -> PolicyChunk:
    return PolicyChunk(
        doc_id=doc_id,
        section=section,
        title="Entitlement",
        retrieval_text=text,
        citation_source=text,
    )


def make_output(
    *,
    answered: bool = True,
    answer: str = "Employees receive 20 working days.",
    citations: list[dict[str, str]] | None = None,
) -> str:
    if citations is None:
        citations = [
            {
                "doc_id": "01_annual_leave_policy",
                "section": "3",
                "quote": "20 working days",
            }
        ] if answered else []
    return json.dumps({"answered": answered, "answer": answer, "citations": citations})


def make_service(
    output: str,
    *,
    provider_vectors: list[list[float]] | None = None,
    chunks: list[PolicyChunk] | None = None,
) -> tuple[PolicyQAService, FakeProvider]:
    policy_chunks = chunks or [make_chunk()]
    provider = FakeProvider(output, vectors=provider_vectors)
    service = PolicyQAService(
        chunks=policy_chunks,
        document_vectors=[[1.0, 0.0] for _ in policy_chunks],
        provider=provider,
        settings=make_settings(),
    )
    return service, provider


def test_service_returns_answer_with_verified_retrieved_citation() -> None:
    service, provider = make_service(make_output())
    question = "  How much annual leave do I receive?  "

    response = service.answer(question)

    assert response == AskResponse(
        question=question,
        answered=True,
        answer="Employees receive 20 working days.",
        citations=[
            {
                "doc_id": "01_annual_leave_policy",
                "section": "3",
                "quote": "20 working days",
            }
        ],
    )
    assert provider.embedding_calls == [([question], "RETRIEVAL_QUERY")]
    assert len(provider.prompts) == 1


def test_service_uses_fixed_refusal_text_when_model_declines() -> None:
    service, _ = make_service(
        make_output(
            answered=False,
            answer="The documents are silent, so perhaps the answer is 30 days.",
        )
    )

    response = service.answer("Is pet leave available?")

    assert response.answered is False
    assert response.answer == REFUSAL_TEXT
    assert response.citations == []


@pytest.mark.parametrize(
    ("citation", "message"),
    [
        (
            {"doc_id": "01_annual_leave_policy", "section": "8", "quote": "20 working days"},
            "outside the retrieved evidence",
        ),
        (
            {"doc_id": "01_annual_leave_policy", "section": "3", "quote": "25 working days"},
            "not present in source",
        ),
    ],
)
def test_service_rejects_unsupported_citations(
    citation: dict[str, str],
    message: str,
) -> None:
    service, _ = make_service(make_output(citations=[citation]))

    with pytest.raises(ModelOutputError, match=message):
        service.answer("How much annual leave?")


def test_service_treats_invalid_model_json_or_schema_as_internal_failure() -> None:
    invalid_outputs = (
        "not JSON",
        '{"answered":true,"answer":"No citation fields","citations":[],"extra":1}',
        make_output(
            answered=False,
            citations=[
                {
                    "doc_id": "01_annual_leave_policy",
                    "section": "3",
                    "quote": "20 working days",
                }
            ],
        ),
    )

    for output in invalid_outputs:
        service, _ = make_service(output)
        with pytest.raises(ModelOutputError, match="required JSON schema"):
            service.answer("How much annual leave?")


def test_service_rejects_query_embedding_count_mismatch() -> None:
    service, _ = make_service(make_output(), provider_vectors=[])

    with pytest.raises(RuntimeError, match="exactly one vector"):
        service.answer("How much annual leave?")
