import csv
from pathlib import Path

import pytest

from company_policy_qa_assistant import evaluate

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "reference-materials" / "test_questions.csv"


def test_question_file_contains_the_expected_15_unique_items() -> None:
    questions = evaluate._load_questions(QUESTIONS)

    assert len(questions) == 15
    assert len({row["id"] for row in questions}) == 15


def test_question_loader_rejects_wrong_columns_and_duplicate_ids(tmp_path: Path) -> None:
    invalid_columns = tmp_path / "invalid-columns.csv"
    invalid_columns.write_text("key,prompt\n1,Question?\n", encoding="utf-8")
    with pytest.raises(ValueError, match="id.*question"):
        evaluate._load_questions(invalid_columns)

    duplicate_ids = tmp_path / "duplicate-ids.csv"
    duplicate_ids.write_text(
        "id,question\n" + "".join(f"same,Question {index}?\n" for index in range(15)),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unique"):
        evaluate._load_questions(duplicate_ids)


def test_http_post_uses_httpx2_and_decodes_json(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class FakeResponse:
        status_code = 200
        content = b'{"status":"ok"}'

    def fake_post(url: str, *, json: dict[str, str], timeout: float) -> FakeResponse:
        captured.update({"url": url, "json": json, "timeout": timeout})
        return FakeResponse()

    monkeypatch.setattr(evaluate.httpx2, "post", fake_post)

    status, payload = evaluate.post_question("http://localhost:8000/", "Question?")

    assert status == 200
    assert payload == {"status": "ok"}
    assert captured == {
        "url": "http://localhost:8000/ask",
        "json": {"question": "Question?"},
        "timeout": 60.0,
    }


def test_evaluation_records_api_failures_as_explained_contract_outcomes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        evaluate,
        "post_question",
        lambda base_url, question: (500, {"error": "provider unavailable"}),
    )
    output = tmp_path / "results.csv"

    counts = evaluate.run_evaluation("http://example.invalid", QUESTIONS, output)

    assert counts == {"correct": 0, "correct_refusal": 0, "failures": 15}
    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 15
    assert rows[0]["answered"] == ""
    assert rows[0]["answer"] == ""
    assert rows[0]["outcome"] == "incorrect"
    assert "provider unavailable" in rows[0]["notes"]


def test_evaluation_collects_manual_outcomes_and_formats_citations(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fake_post(base_url: str, question: str) -> tuple[int, dict[str, object]]:
        return 200, {
            "question": question,
            "answered": True,
            "answer": "The policy supports this response.",
            "citations": [
                {
                    "doc_id": "04_business_travel_policy",
                    "section": "4",
                    "quote": "hotel limit",
                },
                {
                    "doc_id": "05_expense_reimbursement_policy",
                    "section": "3",
                    "quote": "approval",
                },
            ],
        }

    answers = iter([value for _ in range(15) for value in ("partially_correct", "Needs review.")])
    monkeypatch.setattr(evaluate, "post_question", fake_post)
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    output = tmp_path / "nested" / "results.csv"

    counts = evaluate.run_evaluation("http://example.invalid", QUESTIONS, output)

    assert counts == {"correct": 0, "correct_refusal": 0, "failures": 15}
    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["citations"] == (
        "04_business_travel_policy#4;05_expense_reimbursement_policy#3"
    )
    assert rows[0]["outcome"] == "partially_correct"
    assert rows[0]["notes"] == "Needs review."


def test_contract_failure_is_recorded_without_manual_label(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        evaluate,
        "post_question",
        lambda base_url, question: (
            200,
            {"question": "not echoed", "answered": True, "answer": "Answer", "citations": []},
        ),
    )
    output = tmp_path / "results.csv"

    counts = evaluate.run_evaluation("http://example.invalid", QUESTIONS, output)

    assert counts == {"correct": 0, "correct_refusal": 0, "failures": 15}
    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert "did not echo" in rows[0]["notes"]
    assert rows[0]["outcome"] == "incorrect"


def test_citation_cell_format_matches_the_contract() -> None:
    citations = [
        {"doc_id": "04_business_travel_policy", "section": "4", "quote": "hotel limit"},
        {
            "doc_id": "05_expense_reimbursement_policy",
            "section": "3",
            "quote": "approval",
        },
    ]

    assert evaluate._format_citations(citations) == (
        "04_business_travel_policy#4;05_expense_reimbursement_policy#3"
    )
