from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence

from .config import Settings
from .models import PolicyChunk

TOKEN_RE = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.casefold())


class _BM25Index:
    """Precompute term statistics for section text and rank lexical matches."""

    def __init__(self, documents: Sequence[str]) -> None:
        tokenized = [_tokenize(document) for document in documents]
        self._term_frequencies = [Counter(tokens) for tokens in tokenized]
        self._document_lengths = [len(tokens) for tokens in tokenized]
        self._average_length = (
            sum(self._document_lengths) / len(self._document_lengths)
            if self._document_lengths
            else 0.0
        )
        self._document_frequency: Counter[str] = Counter()
        for term_frequencies in self._term_frequencies:
            self._document_frequency.update(term_frequencies.keys())

    def rank(self, query: str, limit: int) -> list[int]:
        """Return positive-scoring document indexes in deterministic BM25 order."""
        query_terms = set(_tokenize(query))
        if limit <= 0 or not query_terms or not self._average_length:
            return []

        document_count = len(self._term_frequencies)
        scored_documents: list[tuple[int, float]] = []
        for index, term_frequencies in enumerate(self._term_frequencies):
            document_length = self._document_lengths[index]
            score = 0.0
            for term in query_terms:
                term_frequency = term_frequencies.get(term, 0)
                if not term_frequency:
                    continue
                document_frequency = self._document_frequency[term]
                inverse_frequency = math.log(
                    1.0
                    + (document_count - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                length_normalization = 1.5 * (
                    1.0 - 0.75 + 0.75 * document_length / self._average_length
                )
                score += (
                    inverse_frequency
                    * term_frequency
                    * (1.5 + 1.0)
                    / (term_frequency + length_normalization)
                )
            if score > 0.0:
                scored_documents.append((index, score))

        scored_documents.sort(key=lambda item: (-item[1], item[0]))
        return [index for index, _ in scored_documents[:limit]]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], *, k: int) -> list[int]:
    """Fuse ranked document indexes using reciprocal rank contributions."""
    if k <= 0:
        raise ValueError("RRF k must be greater than zero")

    fused_scores: defaultdict[int, float] = defaultdict(float)
    for ranking in rankings:
        seen: set[int] = set()
        for rank, index in enumerate(ranking, start=1):
            if index in seen:
                continue
            seen.add(index)
            fused_scores[index] += 1.0 / (k + rank)

    return sorted(fused_scores, key=lambda index: (-fused_scores[index], index))


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    dot_product = sum(left_value * right_value for left_value, right_value in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot_product / (left_norm * right_norm)


class HybridRetriever:
    """Combine local BM25 and cosine rankings for policy-section retrieval."""

    def __init__(
        self,
        chunks: Sequence[PolicyChunk],
        document_vectors: Sequence[Sequence[float]],
        settings: Settings,
    ) -> None:
        if not chunks:
            raise ValueError("At least one policy section is required for retrieval")
        if len(chunks) != len(document_vectors):
            raise ValueError("Every policy section must have one document embedding")
        if min(
            settings.bm25_candidates,
            settings.vector_candidates,
            settings.context_chunks,
            settings.rrf_k,
        ) <= 0:
            raise ValueError("Retrieval candidate counts and RRF k must be greater than zero")

        expected_dimensions = settings.embedding_dimensions
        for vector in document_vectors:
            if len(vector) != expected_dimensions:
                raise ValueError(
                    f"Expected {expected_dimensions}-dimensional document embeddings"
                )
            if not all(math.isfinite(value) for value in vector):
                raise ValueError("Document embeddings must contain only finite values")

        self._chunks = tuple(chunks)
        self._document_vectors = tuple(tuple(vector) for vector in document_vectors)
        self._settings = settings
        self._bm25 = _BM25Index([chunk.retrieval_text for chunk in self._chunks])

    def retrieve(self, query: str, query_vector: Sequence[float]) -> list[PolicyChunk]:
        """Fuse BM25 and vector ranks with RRF and return the configured context sections."""
        if len(query_vector) != self._settings.embedding_dimensions:
            raise ValueError(
                f"Expected a {self._settings.embedding_dimensions}-dimensional query embedding"
            )
        if not all(math.isfinite(value) for value in query_vector):
            raise ValueError("Query embedding must contain only finite values")

        lexical_ranking = self._bm25.rank(query, self._settings.bm25_candidates)
        vector_scores = [
            (_cosine_similarity(query_vector, vector), index)
            for index, vector in enumerate(self._document_vectors)
        ]
        vector_scores.sort(key=lambda item: (-item[0], item[1]))
        vector_ranking = [index for _, index in vector_scores[: self._settings.vector_candidates]]

        fused_ranking = reciprocal_rank_fusion(
            [lexical_ranking, vector_ranking],
            k=self._settings.rrf_k,
        )
        return [self._chunks[index] for index in fused_ranking[: self._settings.context_chunks]]
