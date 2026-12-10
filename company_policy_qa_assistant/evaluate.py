from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import httpx2

OUTCOMES = (
    "correct",
    "partially_correct",
    "incorrect",
    "correct_refusal",
    "wrong_refusal",
    "missed_refusal",
)
RESULT_COLUMNS = ("id", "question", "answered", "answer", "citations", "outcome", "notes")
EXPECTED_QUESTION_COUNT = 15
HTTP_TIMEOUT_SECONDS = 60.0
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUESTION_FILE = PROJECT_ROOT / "reference-materials" / "test_questions.csv"


def _decode_object(body: bytes) -> dict[str, Any]:
    try:
        value = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {"_response_error": "Response body was not valid UTF-8 JSON."}
    if not isinstance(value, dict):
        return {"_response_error": "Response JSON was not an object."}
    return value


def post_question(base_url: str, question: str) -> tuple[int, dict[str, Any]]:
    """POST one question and return its HTTP status with a decoded JSON object."""
    url = f"{base_url.rstrip('/')}/ask"
    try:
        response = httpx2.post(
            url,
            json={"question": question},
            timeout=HTTP_TIMEOUT_SECONDS,
        )
    except httpx2.HTTPError as exc:
        return 0, {"error": f"Request failed: {exc}"}
    return response.status_code, _decode_object(response.content)


def _success_payload_problem(payload: dict[str, Any], question: str) -> str | None:
    if "_response_error" in payload:
        return str(payload["_response_error"])
    if payload.get("question") != question:
        return "Response did not echo the submitted question exactly."

    answered = payload.get("answered")
    if not isinstance(answered, bool):
        return "Response field 'answered' was not a boolean."
    answer = payload.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return "Response field 'answer' was not a non-empty string."
    citations = payload.get("citations")
    if not isinstance(citations, list):
        return "Response field 'citations' was not an array."
    if answered and not citations:
        return "Answered response contained no citations."
    if not answered and citations:
        return "Refusal response contained citations; the contract requires an empty array."

    for citation in citations:
        if not isinstance(citation, dict):
            return "A citation was not an object."
        required_fields = ("doc_id", "section", "quote")
        if not all(
            isinstance(citation.get(field), str) and citation[field].strip()
            for field in required_fields
        ):
            return "A citation was missing a non-empty doc_id, section, or quote."
    return None


def _format_citations(citations: list[dict[str, Any]]) -> str:
    """Format citation identifiers in the semicolon-separated results-file form."""
    return ";".join(f"{citation['doc_id']}#{citation['section']}" for citation in citations)


def _failure_row(question_id: str, question: str, status: int, message: str) -> dict[str, str]:
    status_text = str(status) if status else "no HTTP response"
    return {
        "id": question_id,
        "question": question,
        "answered": "",
        "answer": "",
        "citations": "",
        "outcome": "incorrect",
        "notes": f"API/contract failure ({status_text}): {message}",
    }


def _ask_outcome() -> str:
    while True:
        outcome = input(f"Outcome {OUTCOMES}: ").strip()
        if outcome in OUTCOMES:
            return outcome
        print("Enter one of the six contract labels exactly.")


def _ask_notes() -> str:
    while True:
        notes = input("Explain the issue and policy evidence briefly: ").strip()
        if notes:
            return notes
        print("A brief explanation is required for this outcome.")


def _load_questions(question_file: Path) -> list[dict[str, str]]:
    """Load the fixed evaluation set and reject missing, duplicate, or incomplete rows."""
    with question_file.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"id", "question"}.issubset(reader.fieldnames):
            raise ValueError("Question CSV must contain 'id' and 'question' columns")

        questions: list[dict[str, str]] = []
        for row in reader:
            question_id = row.get("id")
            question = row.get("question")
            if not isinstance(question_id, str) or not question_id.strip():
                raise ValueError("Every test row must include a non-empty id")
            if not isinstance(question, str) or not question.strip():
                raise ValueError("Every test row must include a non-empty question")
            questions.append({"id": question_id.strip(), "question": question})

    if len(questions) != EXPECTED_QUESTION_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_QUESTION_COUNT} questions, found {len(questions)}"
        )
    ids = [item["id"] for item in questions]
    if len(set(ids)) != len(ids):
        raise ValueError("Question IDs must be unique")
    return questions


def run_evaluation(
    base_url: str,
    question_file: Path,
    result_file: Path,
) -> dict[str, int]:
    """Call the API for each question, collect manual judgments, and write results.csv."""
    questions = _load_questions(question_file)
    rows: list[dict[str, str]] = []

    for index, item in enumerate(questions, start=1):
        question_id = item["id"]
        question = item["question"]
        print(f"\n[{index}/{len(questions)}] ID {question_id}: {question}")
        status, payload = post_question(base_url, question)
        if status != 200:
            message = str(payload.get("error", payload.get("_response_error", "API failure")))
            print(f"HTTP/API failure ({status}): {message}")
            rows.append(_failure_row(question_id, question, status, message))
            continue

        problem = _success_payload_problem(payload, question)
        if problem:
            print(f"API contract failure: {problem}")
            rows.append(_failure_row(question_id, question, status, problem))
            continue

        answered = payload["answered"]
        answer = payload["answer"]
        citations = payload["citations"]
        print(f"answered={answered}\nanswer={answer}\ncitations={citations}")
        outcome = _ask_outcome()
        notes = "" if outcome in ("correct", "correct_refusal") else _ask_notes()
        rows.append(
            {
                "id": question_id,
                "question": question,
                "answered": str(answered).lower(),
                "answer": answer,
                "citations": _format_citations(citations),
                "outcome": outcome,
                "notes": notes,
            }
        )

    result_file.parent.mkdir(parents=True, exist_ok=True)
    with result_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    counts = {
        "correct": sum(row["outcome"] == "correct" for row in rows),
        "correct_refusal": sum(row["outcome"] == "correct_refusal" for row in rows),
        "failures": sum(row["outcome"] not in ("correct", "correct_refusal") for row in rows),
    }
    print(f"\nWrote {result_file}")
    print(
        "Summary: "
        f"correct answers={counts['correct']}, "
        f"correct refusals={counts['correct_refusal']}, "
        f"failures={counts['failures']}"
    )
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run and manually adjudicate the 15-question policy test set."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTION_FILE)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results.csv")
    args = parser.parse_args(argv)

    try:
        run_evaluation(args.base_url, args.questions, args.output)
    except (OSError, ValueError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
