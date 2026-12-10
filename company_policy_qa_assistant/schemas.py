from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AskRequest(BaseModel):
    """Validated request shape for the policy question endpoint."""

    question: str = Field(min_length=1, max_length=1000, strict=True)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be empty")
        return value


class Citation(BaseModel):
    """Structured citation identifying a supporting policy section and quote."""

    model_config = ConfigDict(extra="forbid", strict=True)

    doc_id: str = Field(min_length=1)
    section: str = Field(min_length=1)
    quote: str = Field(min_length=1)

    @field_validator("doc_id", "section", "quote")
    @classmethod
    def citation_values_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("citation fields must not be empty")
        return value


class AskResponse(BaseModel):
    """Public response shape with citation rules for answers and refusals."""

    model_config = ConfigDict(extra="forbid", strict=True)

    question: str = Field(min_length=1, max_length=1000)
    answered: bool
    answer: str = Field(min_length=1)
    citations: list[Citation]

    @field_validator("question", "answer")
    @classmethod
    def response_text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("response text must not be empty")
        return value

    @model_validator(mode="after")
    def enforce_citation_consistency(self) -> Self:
        if self.answered and not self.citations:
            raise ValueError("answered responses require at least one citation")
        if not self.answered and self.citations:
            raise ValueError("refusal responses must not include citations")
        return self


class ModelDraft(BaseModel):
    """Strict Gemini JSON shape before the service adds the original question."""

    model_config = ConfigDict(extra="forbid", strict=True)

    answered: bool
    answer: str = Field(min_length=1)
    citations: list[Citation]

    @field_validator("answer")
    @classmethod
    def answer_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("answer must not be empty")
        return value

    @model_validator(mode="after")
    def enforce_citation_consistency(self) -> Self:
        if self.answered and not self.citations:
            raise ValueError("answered drafts require at least one citation")
        if not self.answered and self.citations:
            raise ValueError("refusal drafts must not include citations")
        return self
