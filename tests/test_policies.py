from pathlib import Path

import pytest

from company_policy_qa_assistant.models import PolicyChunk
from company_policy_qa_assistant.policies import (
    PolicyFormatError,
    load_policy_chunks,
    parse_policy_text,
)

ROOT = Path(__file__).resolve().parents[1]


def test_parser_creates_one_chunk_per_numbered_section() -> None:
    text = (
        "FICTION NOTICE\n# Example Policy\n\n"
        "## 1. Purpose\nA purpose.\n\n## 2. Scope\nA scope."
    )
    chunks = parse_policy_text(text, "example_policy")

    assert chunks == [
        PolicyChunk(
            doc_id="example_policy",
            section="1",
            title="Purpose",
            retrieval_text="## 1. Purpose\nA purpose.",
            citation_source="## 1. Purpose\nA purpose.",
            front_matter_source="FICTION NOTICE\n# Example Policy",
        ),
        PolicyChunk(
            doc_id="example_policy",
            section="2",
            title="Scope",
            retrieval_text="## 2. Scope\nA scope.",
            citation_source="## 2. Scope\nA scope.",
            front_matter_source="",
        ),
    ]
    assert chunks[0].key == "example_policy#1"
    assert "FICTION NOTICE" not in chunks[0].retrieval_text
    assert chunks[0].front_matter_source.startswith("FICTION NOTICE")
    assert chunks[1].front_matter_source == ""


def test_loader_discovers_varied_document_and_section_counts(tmp_path: Path) -> None:
    (tmp_path / "one.md").write_text("## 1. Purpose\nOne section.", encoding="utf-8")
    (tmp_path / "two.md").write_text(
        "## 1. Scope\nFirst.\n\n## 2. Rules\nSecond.\n\n## 3. Review\nThird.",
        encoding="utf-8",
    )

    chunks = load_policy_chunks(tmp_path)

    assert [(chunk.doc_id, chunk.section) for chunk in chunks] == [
        ("one", "1"),
        ("two", "1"),
        ("two", "2"),
        ("two", "3"),
    ]


def test_loader_reads_all_bundled_markdown_policies() -> None:
    policy_dir = ROOT / "policies"
    policy_files = sorted(policy_dir.glob("*.md"))

    chunks = load_policy_chunks(policy_dir)

    assert {chunk.doc_id for chunk in chunks} == {path.stem for path in policy_files}
    assert all(chunk.title and chunk.citation_source for chunk in chunks)


def test_missing_policy_directory_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(PolicyFormatError, match="does not exist"):
        load_policy_chunks(tmp_path / "missing")


def test_empty_policy_directory_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(PolicyFormatError, match="No Markdown policy files"):
        load_policy_chunks(tmp_path)


def test_unusable_file_aborts_policy_loading(tmp_path: Path) -> None:
    (tmp_path / "01_valid.md").write_text("## 1. Purpose\nValid.", encoding="utf-8")
    (tmp_path / "02_invalid.md").write_text("## Appendix\nInvalid.", encoding="utf-8")

    with pytest.raises(PolicyFormatError, match="02_invalid.md.*numbered"):
        load_policy_chunks(tmp_path)


def test_nonconsecutive_sections_are_rejected() -> None:
    with pytest.raises(PolicyFormatError, match="consecutive"):
        parse_policy_text("## 1. First\nText\n## 3. Third\nText", "bad_policy")


def test_unnumbered_level_two_heading_is_rejected() -> None:
    with pytest.raises(PolicyFormatError, match="unnumbered"):
        parse_policy_text("## 1. First\nText\n## Appendix\nOther text", "bad_policy")
