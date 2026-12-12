import asyncio
from pathlib import Path

from httpx2 import ASGITransport, AsyncClient

from company_policy_qa_assistant.app import create_app
from company_policy_qa_assistant.config import Settings
from company_policy_qa_assistant.schemas import AskResponse


def make_settings(*, timeout: int = 55) -> Settings:
    return Settings(
        api_key=None,
        generation_model="test-generation",
        embedding_model="test-embedding",
        embedding_dimensions=2,
        embedding_batch_size=10,
        gemini_timeout_ms=1000,
        port=8000,
        policy_dir=Path("policies"),
        request_timeout_seconds=timeout,
    )


class FakeService:
    def __init__(self) -> None:
        self.questions: list[str] = []

    def answer(self, question: str) -> AskResponse:
        self.questions.append(question)
        return AskResponse(
            question=question,
            answered=True,
            answer="Permanent employees receive 20 working days.",
            citations=[
                {
                    "doc_id": "01_annual_leave_policy",
                    "section": "3",
                    "quote": "20 working days",
                }
            ],
        )


def test_health_and_valid_ask_response_shape() -> None:
    async def make_requests() -> None:
        service = FakeService()
        app = create_app(lambda: service, settings=make_settings())
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            health = await client.get("/health")
            question = "How much annual leave do I get?"
            response = await client.post("/ask", json={"question": question})

        assert health.status_code == 200
        assert health.json() == {"status": "ok"}
        assert response.status_code == 200
        assert response.json() == {
            "question": question,
            "answered": True,
            "answer": "Permanent employees receive 20 working days.",
            "citations": [
                {"doc_id": "01_annual_leave_policy", "section": "3", "quote": "20 working days"}
            ],
        }
        assert service.questions == [question]

    asyncio.run(make_requests())


def test_request_validation_uses_short_contract_error_shape() -> None:
    async def make_requests() -> None:
        factory_calls: list[bool] = []

        def make_unused_service() -> FakeService:
            factory_calls.append(True)
            return FakeService()

        app = create_app(make_unused_service, settings=make_settings())
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            cases = [
                ({}, {"error": "question is required."}),
                ({"question": ""}, {"error": "question must not be empty."}),
                ({"question": "   "}, {"error": "question must not be empty."}),
                (
                    {"question": "x" * 1001},
                    {"error": "question must be 1,000 characters or fewer."},
                ),
                ({"question": 42}, {"error": "question must be a string."}),
            ]
            for body, expected in cases:
                response = await client.post("/ask", json=body)
                assert response.status_code == 422
                assert response.json() == expected

            malformed = await client.post(
                "/ask",
                content="not-json",
                headers={"Content-Type": "application/json"},
            )
            wrong_media_type = await client.post(
                "/ask",
                content='{"question":"Any question?"}',
                headers={"Content-Type": "text/plain"},
            )
            not_object = await client.post("/ask", json=["not", "an", "object"])

        assert malformed.status_code == 422
        assert malformed.json() == {"error": "Request body must be valid JSON."}
        assert wrong_media_type.status_code == 422
        assert wrong_media_type.json() == {"error": "Content-Type must be application/json."}
        assert not_object.status_code == 422
        assert not_object.json() == {"error": "Request body must be a JSON object."}
        assert factory_calls == []

    asyncio.run(make_requests())


def test_health_and_invalid_questions_do_not_build_service() -> None:
    async def make_requests() -> None:
        factory_calls: list[bool] = []

        def make_unused_service() -> FakeService:
            factory_calls.append(True)
            return FakeService()

        app = create_app(make_unused_service, settings=make_settings())
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            await client.get("/health")
            await client.post("/ask", json={"question": " "})
        assert factory_calls == []

    asyncio.run(make_requests())


def test_internal_failure_is_not_returned_as_refusal() -> None:
    class BrokenService:
        def answer(self, question: str) -> AskResponse:
            raise RuntimeError("provider unavailable")

    async def make_request() -> None:
        app = create_app(lambda: BrokenService(), settings=make_settings())
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/ask", json={"question": "Any question?"})
        assert response.status_code == 500
        assert response.json() == {
            "error": "The policy assistant could not complete the request."
        }

    asyncio.run(make_request())
