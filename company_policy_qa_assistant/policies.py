from __future__ import annotations

import re
from pathlib import Path

from .models import PolicyChunk

NUMBERED_SECTION_RE = re.compile(r"(?m)^##[ \t]+(\d+)\.[ \t]+(.+?)\s*$")
LEVEL_TWO_HEADING_RE = re.compile(r"(?m)^##[ \t]+.*$")


class PolicyFormatError(ValueError):
    """Raised when policy files cannot be read or parsed as numbered sections."""


def parse_policy_text(text: str, doc_id: str) -> list[PolicyChunk]:
    """Turn numbered Markdown sections into chunks with distinct search and source text."""
    matches = list(NUMBERED_SECTION_RE.finditer(text))
    if not matches:
        raise PolicyFormatError(f"{doc_id}: no numbered level-two sections found")

    level_two_headings = list(LEVEL_TWO_HEADING_RE.finditer(text))
    if len(level_two_headings) != len(matches):
        raise PolicyFormatError(f"{doc_id}: found an unnumbered level-two heading")

    numbers = [int(match.group(1)) for match in matches]
    if numbers != list(range(1, len(numbers) + 1)):
        raise PolicyFormatError(
            f"{doc_id}: section numbers must be consecutive from 1; found {numbers}"
        )

    opening_material = text[: matches[0].start()].strip()
    chunks: list[PolicyChunk] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        section_source = text[match.start() : end].strip()
        section_number = str(int(match.group(1)))
        title = match.group(2).strip()
        retrieval_text = section_source
        if index == 0 and opening_material:
            retrieval_text = f"{opening_material}\n\n{section_source}"

        chunks.append(
            PolicyChunk(
                doc_id=doc_id,
                section=section_number,
                title=title,
                retrieval_text=retrieval_text,
                citation_source=section_source,
            )
        )
    return chunks


def load_policy_chunks(policy_dir: Path) -> list[PolicyChunk]:
    """Discover Markdown policy files and fail rather than return partial results."""
    if not policy_dir.exists():
        raise PolicyFormatError(f"Policy directory does not exist: {policy_dir}")
    if not policy_dir.is_dir():
        raise PolicyFormatError(f"Policy path is not a directory: {policy_dir}")

    policy_files = sorted(path for path in policy_dir.glob("*.md") if path.is_file())
    if not policy_files:
        raise PolicyFormatError(f"No Markdown policy files found in {policy_dir}")

    chunks: list[PolicyChunk] = []
    for path in policy_files:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise PolicyFormatError(f"Could not read policy file {path.name}: {exc}") from exc

        try:
            file_chunks = parse_policy_text(text, path.stem)
        except PolicyFormatError as exc:
            raise PolicyFormatError(f"Could not parse policy file {path.name}: {exc}") from exc
        chunks.extend(file_chunks)

    if not chunks:
        raise PolicyFormatError(f"No numbered policy sections found in {policy_dir}")
    return chunks
