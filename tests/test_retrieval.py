from pathlib import Path

import pytest

from company_policy_qa_assistant.config import Settings
from company_policy_qa_assistant.models import PolicyChunk
from company_policy_qa_assistant.retrieval import HybridRetriever, reciprocal_rank_fusion


def make_chunk(doc_id: str, text: str) -> PolicyChunk:
    return PolicyChunk(
        doc_id=doc_id,
        section="1",
        title="Section",
        retrieval_text=text,
        citation_source=text,
    )


def make_settings(
    *,
    dimensions: int = 2,
    bm25_candidates: int = 5,
    vector_candidates: int = 5,
    context_chunks: int = 5,
    rrf_k: int = 60,
) -> Settings:
    return Settings(
        api_key=None,
        generation_model="gemini-3.5-flash-lite",
        embedding_model="gemini-embedding-001",
        embedding_dimensions=dimensions,
        embedding_batch_size=100,
        gemini_timeout_ms=45_000,
        port=8000,
        policy_dir=Path("policies"),
        request_timeout_seconds=55,
        bm25_candidates=bm25_candidates,
        vector_candidates=vector_candidates,
        context_chunks=context_chunks,
        rrf_k=rrf_k,
    )


def test_retriever_fuses_bm25_and_vector_candidates_with_rrf() -> None:
    chunks = [
        make_chunk("annual_policy", "Annual leave policy applies to all employees."),
        make_chunk("travel_policy", "Business travel hotel requires manager approval."),
        make_chunk("leave_requests", "Annual leave approval process."),
        make_chunk("remote_policy", "Remote work is allowed with manager approval."),
    ]
    vectors = [[1.0, 0.0], [0.8, 0.2], [0.0, 1.0], [0.1, 0.9]]
    retriever = HybridRetriever(
        chunks,
        vectors,
        make_settings(bm25_candidates=2, vector_candidates=2, context_chunks=3),
    )

    results = retriever.retrieve("annual leave", [0.0, 1.0])

    assert [chunk.doc_id for chunk in results] == [
        "leave_requests",
        "annual_policy",
        "remote_policy",
    ]


def test_vector_candidates_can_retrieve_without_lexical_overlap() -> None:
    chunks = [
        make_chunk("first", "Travel approvals."),
        make_chunk("second", "Hybrid work."),
        make_chunk("third", "Leave requests."),
    ]
    vectors = [[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]]
    retriever = HybridRetriever(
        chunks,
        vectors,
        make_settings(bm25_candidates=2, vector_candidates=2, context_chunks=2),
    )

    results = retriever.retrieve("unmatchedterm", [0.0, 1.0])

    assert [chunk.doc_id for chunk in results] == ["second", "third"]


def test_rrf_uses_ranks_and_breaks_ties_deterministically() -> None:
    results = reciprocal_rank_fusion([[0, 1], [2, 0]], k=60)

    assert results == [0, 2, 1]


def test_rrf_rejects_nonpositive_k() -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        reciprocal_rank_fusion([[0]], k=0)


def test_retriever_rejects_missing_or_mismatched_document_embeddings() -> None:
    chunks = [make_chunk("first", "A policy section."), make_chunk("second", "Another section.")]

    with pytest.raises(ValueError, match="one document embedding"):
        HybridRetriever(chunks, [[1.0, 0.0]], make_settings())

    with pytest.raises(ValueError, match="Expected 2-dimensional"):
        HybridRetriever(chunks, [[1.0], [0.0]], make_settings())


def test_retriever_validates_query_embedding_dimensions() -> None:
    retriever = HybridRetriever(
        [make_chunk("first", "A policy section.")],
        [[1.0, 0.0]],
        make_settings(),
    )

    with pytest.raises(ValueError, match="2-dimensional query embedding"):
        retriever.retrieve("policy", [1.0])
