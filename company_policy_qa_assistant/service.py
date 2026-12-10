from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from pydantic import ValidationError

from .citations import validate_citations
from .config import Settings
from .models import PolicyChunk
from .prompting import PromptComponents, build_generation_prompt
from .retrieval import HybridRetriever
from .schemas import AskResponse, ModelDraft

REFUSAL_TEXT = "The policy documents do not contain information sufficient to answer this question."


class PolicyProvider(Protocol):
    """Provider operations used by the policy-answering service."""

    def embed_texts(self, texts: list[str], *, task_type: str) -> list[list[float]]: ...

    def generate_json(self, prompt: PromptComponents) -> str: ...


class ModelOutputError(RuntimeError):
    """Raised when generated content cannot satisfy the answer or citation contract."""


class PolicyQAService:
    """Retrieve policy evidence, validate a model draft, and build an API response."""

    def __init__(
        self,
        *,
        chunks: Sequence[PolicyChunk],
        document_vectors: Sequence[Sequence[float]],
        provider: PolicyProvider,
        settings: Settings,
    ) -> None:
        self._provider = provider
        self._retriever = HybridRetriever(chunks, document_vectors, settings)

    def answer(self, question: str) -> AskResponse:
        """Answer from retrieved policy sections or return a fixed evidence-based refusal."""
        query_vectors = self._provider.embed_texts([question], task_type="RETRIEVAL_QUERY")
        if len(query_vectors) != 1:
            raise RuntimeError("Query embedding response did not contain exactly one vector")

        evidence = self._retriever.retrieve(question, query_vectors[0])
        if not evidence:
            return self._refusal(question)

        raw_draft = self._provider.generate_json(build_generation_prompt(question, evidence))
        if not isinstance(raw_draft, str):
            raise ModelOutputError("Gemini returned a non-text generation")
        try:
            draft = ModelDraft.model_validate_json(raw_draft)
        except (ValidationError, TypeError) as exc:
            raise ModelOutputError(
                "Gemini returned a draft that does not match the required JSON schema"
            ) from exc

        if not draft.answered:
            return self._refusal(question)

        try:
            citations = validate_citations(draft.citations, evidence)
        except ValueError as exc:
            raise ModelOutputError(str(exc)) from exc

        return AskResponse(
            question=question,
            answered=True,
            answer=draft.answer.strip(),
            citations=citations,
        )

    @staticmethod
    def _refusal(question: str) -> AskResponse:
        return AskResponse(
            question=question,
            answered=False,
            answer=REFUSAL_TEXT,
            citations=[],
        )
