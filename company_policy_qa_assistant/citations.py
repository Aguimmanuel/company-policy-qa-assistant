from __future__ import annotations

import re
from collections.abc import Iterable

from .models import PolicyChunk
from .schemas import Citation


def normalize_for_quote_check(text: str) -> str:
    """Ignore Markdown formatting and repeated whitespace when checking source quotes."""
    text = text.replace("**", "").replace("__", "").replace("~~", "").replace("`", "")
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", text)
    text = re.sub(r"(?m)^\s*[-*+]\s+", "", text)
    return " ".join(text.split())


def validate_citations(
    citations: Iterable[Citation],
    retrieved: Iterable[PolicyChunk],
) -> list[Citation]:
    """Require each citation to reference retrieved policy text and quote its source."""
    citation_list = list(citations)
    if not citation_list:
        raise ValueError("Answered responses must include at least one citation")

    allowed = {(chunk.doc_id, chunk.section): chunk for chunk in retrieved}
    validated: list[Citation] = []
    seen: set[tuple[str, str, str]] = set()

    for citation in citation_list:
        key = (citation.doc_id, citation.section)
        chunk = allowed.get(key)
        if chunk is None:
            message = (
                "Citation points outside the retrieved evidence: "
                f"{citation.doc_id}#{citation.section}"
            )
            raise ValueError(message)

        normalized_quote = normalize_for_quote_check(citation.quote)
        normalized_source = normalize_for_quote_check(chunk.retrieval_text)
        if not normalized_quote or normalized_quote not in normalized_source:
            raise ValueError(
                f"Citation quote is not present in source: {citation.doc_id}#{citation.section}"
            )

        citation_key = (*key, normalized_quote)
        if citation_key not in seen:
            validated.append(citation)
            seen.add(citation_key)

    return validated
