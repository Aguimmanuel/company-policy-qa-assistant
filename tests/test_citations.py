import pytest

from company_policy_qa_assistant.citations import normalize_for_quote_check, validate_citations
from company_policy_qa_assistant.models import PolicyChunk
from company_policy_qa_assistant.schemas import Citation


def make_chunk(
    *,
    doc_id: str = "01_annual_leave_policy",
    section: str = "3",
    retrieval_text: str = "## 3. Entitlement\n- Employees receive **20 working days**.",
    citation_source: str = "## 3. Entitlement\n- Employees receive **20 working days**.",
    front_matter_source: str = "",
) -> PolicyChunk:
    return PolicyChunk(
        doc_id=doc_id,
        section=section,
        title="Entitlement",
        retrieval_text=retrieval_text,
        citation_source=citation_source,
        front_matter_source=front_matter_source,
    )


def test_normalization_ignores_markdown_and_extra_whitespace() -> None:
    assert normalize_for_quote_check("- **20   working days**") == "20 working days"


def test_citation_must_match_a_retrieved_section_and_source_quote() -> None:
    chunk = make_chunk()

    validated = validate_citations(
        [Citation(doc_id=chunk.doc_id, section="3", quote="20 working days")],
        [chunk],
    )

    assert len(validated) == 1
    with pytest.raises(ValueError, match="not present in source"):
        validate_citations(
            [Citation(doc_id=chunk.doc_id, section="3", quote="25 working days")],
            [chunk],
        )
    with pytest.raises(ValueError, match="outside the retrieved evidence"):
        validate_citations(
            [Citation(doc_id=chunk.doc_id, section="8", quote="20 working days")],
            [chunk],
        )


def test_first_section_cannot_cite_separated_front_matter() -> None:
    front_matter = "FICTIONAL DOCUMENT\n# Annual Leave Policy\nOwner: People & Culture"
    section_text = "## 1. Purpose\nRequesting leave details."
    chunk = make_chunk(
        section="1",
        retrieval_text=section_text,
        citation_source=section_text,
        front_matter_source=front_matter,
    )

    with pytest.raises(ValueError, match="not present in source"):
        validate_citations(
            [Citation(doc_id=chunk.doc_id, section="1", quote="Owner: People & Culture")],
            [chunk],
        )


def test_duplicate_citations_are_returned_once() -> None:
    chunk = make_chunk()
    citation = Citation(doc_id=chunk.doc_id, section="3", quote="20 working days")

    validated = validate_citations([citation, citation], [chunk])

    assert validated == [citation]


def test_answer_cannot_have_an_empty_citation_list() -> None:
    with pytest.raises(ValueError, match="at least one citation"):
        validate_citations([], [make_chunk()])
