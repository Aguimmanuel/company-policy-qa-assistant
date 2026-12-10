import asyncio

from httpx2 import ASGITransport, AsyncClient

from company_policy_qa_assistant.app import create_app


def test_health_returns_ok() -> None:
    async def make_request() -> None:
        transport = ASGITransport(app=create_app())
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    asyncio.run(make_request())
