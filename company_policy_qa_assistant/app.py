from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable
from typing import Protocol

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError, ResponseValidationError
from fastapi.responses import JSONResponse

from .config import Settings
from .policies import load_policy_chunks
from .provider import GeminiProvider
from .schemas import AskRequest, AskResponse
from .service import PolicyQAService

logger = logging.getLogger(__name__)


class AnsweringService(Protocol):
    """Interface needed by the API route and offline test doubles."""

    def answer(self, question: str) -> AskResponse: ...


def build_service(settings: Settings | None = None) -> PolicyQAService:
    """Load policies, build their embeddings, and create the in-memory Q&A service."""
    active_settings = settings or Settings.from_env()
    chunks = load_policy_chunks(active_settings.policy_dir)
    provider = GeminiProvider(active_settings)
    document_vectors = provider.embed_texts(
        [chunk.retrieval_text for chunk in chunks],
        task_type="RETRIEVAL_DOCUMENT",
    )
    service = PolicyQAService(
        chunks=chunks,
        document_vectors=document_vectors,
        provider=provider,
        settings=active_settings,
    )
    logger.info(
        "Policy documents indexed: %d documents, %d chunks.",
        len({chunk.doc_id for chunk in chunks}),
        len(chunks),
    )
    return service


def _validation_message(request: Request, exc: RequestValidationError) -> str:
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type != "application/json" and not media_type.endswith("+json"):
        return "Content-Type must be application/json."

    errors = exc.errors()
    if any(error.get("type") == "json_invalid" for error in errors):
        return "Request body must be valid JSON."
    if not errors:
        return "Request validation failed."

    error = errors[0]
    location = error.get("loc", ())
    error_type = error.get("type")
    if location and location[0] == "body" and len(location) > 1 and location[1] == "question":
        if error_type == "missing":
            return "question is required."
        if error_type in {"string_too_short", "value_error"}:
            return "question must not be empty."
        if error_type == "string_too_long":
            return "question must be 1,000 characters or fewer."
        if error_type == "string_type":
            return "question must be a string."
        return "question is invalid."

    if error_type == "missing":
        return "Request body is required."
    if error_type in {"model_type", "model_attributes_type"}:
        return "Request body must be a JSON object."
    return "Request body is invalid."


def create_app(
    service_factory: Callable[[], AnsweringService] | None = None,
    *,
    settings: Settings | None = None,
) -> FastAPI:
    """Create the API with lazy service construction and contract-shaped errors."""
    app = FastAPI(title="Company Policy Q&A Assistant", version="0.1.0")
    active_settings = settings or Settings.from_env()
    if service_factory is None:

        def factory() -> AnsweringService:
            return build_service(active_settings)

    else:
        factory = service_factory

    service_lock = threading.Lock()
    cached_service: list[AnsweringService] = []

    def get_service() -> AnsweringService:
        if cached_service:
            return cached_service[0]
        with service_lock:
            if not cached_service:
                cached_service.append(factory())
            return cached_service[0]

    @app.exception_handler(RequestValidationError)
    async def request_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        return JSONResponse(status_code=422, content={"error": _validation_message(request, exc)})

    @app.exception_handler(ResponseValidationError)
    async def response_validation_error(
        request: Request,
        exc: ResponseValidationError,
    ) -> JSONResponse:
        logger.error(
            "Policy Q&A response failed schema validation",
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        return JSONResponse(
            status_code=500,
            content={"error": "The policy assistant could not complete the request."},
        )

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Report process health without loading policies or contacting Gemini."""
        return {"status": "ok"}

    @app.post("/ask", response_model=AskResponse)
    async def ask(payload: AskRequest) -> AskResponse | JSONResponse:
        def process_question() -> AskResponse:
            return get_service().answer(payload.question)

        try:
            result = await asyncio.wait_for(
                run_in_threadpool(process_question),
                timeout=active_settings.request_timeout_seconds,
            )
            return result
        except asyncio.TimeoutError:
            logger.error("Policy Q&A request exceeded its response timeout")
            return JSONResponse(
                status_code=500,
                content={"error": "The policy assistant timed out."},
            )
        except Exception:
            logger.exception("Policy Q&A request failed")
            return JSONResponse(
                status_code=500,
                content={"error": "The policy assistant could not complete the request."},
            )

    return app


app = create_app()
