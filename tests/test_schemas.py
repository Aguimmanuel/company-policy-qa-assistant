import pytest
from pydantic import ValidationError

from company_policy_qa_assistant.schemas import AskRequest, AskResponse, Citation, ModelDraft


def valid_citation() -> dict[str, str]:
    return {
        "doc_id": "01_annual_leave_policy",
        "section": "3",
        "quote": "20 working days",
    }


def test_ask_request_preserves_question_and_accepts_length_limits() -> None:
    question = "  How much annual leave do I receive?  "
    request = AskRequest.model_validate({"question": question})
    maximum_length = AskRequest.model_validate({"question": "x" * 1000})

    assert request.question == question
    assert len(maximum_length.question) == 1000


def test_ask_request_rejects_blank_too_long_and_non_string_questions() -> None:
    for value in ("", "   ", "x" * 1001, 42):
        with pytest.raises(ValidationError):
            AskRequest.model_validate({"question": value})


def test_answer_response_requires_citation_and_refusal_has_none() -> None:
    answered = AskResponse.model_validate(
        {
            "question": "How much leave?",
            "answered": True,
            "answer": "20 working days.",
            "citations": [valid_citation()],
        }
    )
    refused = AskResponse.model_validate(
        {
            "question": "Is there a pet policy?",
            "answered": False,
            "answer": "The policy documents do not cover this.",
            "citations": [],
        }
    )

    assert answered.answered is True
    assert refused.answered is False


def test_response_rejects_inconsistent_citations_and_extra_fields() -> None:
    with pytest.raises(ValidationError, match="require at least one citation"):
        AskResponse.model_validate(
            {
                "question": "Question?",
                "answered": True,
                "answer": "An answer.",
                "citations": [],
            }
        )
    with pytest.raises(ValidationError, match="must not include citations"):
        AskResponse.model_validate(
            {
                "question": "Question?",
                "answered": False,
                "answer": "No support.",
                "citations": [valid_citation()],
            }
        )
    with pytest.raises(ValidationError):
        AskResponse.model_validate(
            {
                "question": "Question?",
                "answered": False,
                "answer": "No support.",
                "citations": [],
                "unexpected": "field",
            }
        )


def test_model_draft_parses_strict_json_and_forbids_unexpected_fields() -> None:
    draft = ModelDraft.model_validate_json(
        '{"answered":true,"answer":"20 working days.","citations":['
        '{"doc_id":"01_annual_leave_policy","section":"3",'
        '"quote":"20 working days"}]}'
    )

    assert draft.answered is True
    assert isinstance(draft.citations[0], Citation)

    with pytest.raises(ValidationError):
        ModelDraft.model_validate(
            {
                "answered": False,
                "answer": "No support.",
                "citations": [],
                "question": "not part of the model draft",
            }
        )


def test_model_draft_enforces_refusal_and_citation_consistency() -> None:
    with pytest.raises(ValidationError, match="answered drafts require"):
        ModelDraft.model_validate(
            {"answered": True, "answer": "An answer.", "citations": []}
        )
    with pytest.raises(ValidationError, match="refusal drafts must not"):
        ModelDraft.model_validate(
            {"answered": False, "answer": "No support.", "citations": [valid_citation()]}
        )
