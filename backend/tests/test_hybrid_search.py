from threading import Barrier
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from app.core.config import settings
from app.models.retrieval import (
    HybridSearchRequest,
    RetrievedChunk,
    SearchRequest,
    SearchResponse,
    SparseSearchRequest,
    SparseSearchResponse,
)
from app.retrieval.hybrid_search import HybridSearchService


def make_chunk(
    point_id: str,
    score: float,
    document_id: str = "document-1",
    page_number: int = 1,
) -> RetrievedChunk:
    return RetrievedChunk(
        point_id=point_id,
        chunk_id=f"chunk-{point_id}",
        document_id=document_id,
        filename=f"{document_id}.pdf",
        page_number=page_number,
        chunk_index=0,
        text=f"Research passage {point_id}",
        score=score,
        citation=f"{document_id}.pdf, p. {page_number}",
    )


def make_dense_response(
    chunks: list[RetrievedChunk],
) -> SearchResponse:
    return SearchResponse(
        query="attention",
        total_results=len(chunks),
        top_k=5,
        score_threshold=0.3,
        retrieval_time_ms=120.0,
        results=chunks,
    )


def make_sparse_response(
    chunks: list[RetrievedChunk],
) -> SparseSearchResponse:
    return SparseSearchResponse(
        query="attention",
        total_results=len(chunks),
        top_k=5,
        corpus_size=20,
        retrieval_time_ms=80.0,
        results=chunks,
    )


@pytest.fixture
def dense_service():
    service = Mock()

    service.search.return_value = make_dense_response(
        [
            make_chunk("A", 0.89),
            make_chunk("B", 0.83),
            make_chunk("C", 0.78),
        ]
    )

    return service


@pytest.fixture
def sparse_service():
    service = Mock()

    service.search.return_value = make_sparse_response(
        [
            make_chunk("C", 5.84),
            make_chunk("A", 4.32),
            make_chunk("D", 3.91),
        ]
    )

    return service


@pytest.fixture
def hybrid_service(dense_service, sparse_service):
    return HybridSearchService(
        dense_service=dense_service,
        sparse_service=sparse_service,
    )


# --------------------------------------------------
# Request validation
# --------------------------------------------------


def test_default_request_values():
    request = HybridSearchRequest(
        query="attention",
    )

    assert request.top_k == settings.RETRIEVAL_TOP_K
    assert request.dense_top_k == settings.RETRIEVAL_TOP_K
    assert request.sparse_top_k == settings.RETRIEVAL_TOP_K

    assert (
        request.score_threshold
        == settings.RETRIEVAL_SCORE_THRESHOLD
    )


def test_query_is_trimmed():
    request = HybridSearchRequest(
        query="  attention  ",
    )

    assert request.query == "attention"


@pytest.mark.parametrize(
    "query",
    ["", "   "],
)
def test_invalid_query(query):
    with pytest.raises(ValidationError):
        HybridSearchRequest(query=query)


@pytest.mark.parametrize(
    "field",
    ["top_k", "dense_top_k", "sparse_top_k"],
)
def test_invalid_candidate_count(field):
    with pytest.raises(ValidationError):
        HybridSearchRequest(
            query="attention",
            **{field: 0},
        )


@pytest.mark.parametrize(
    "field",
    ["top_k", "dense_top_k", "sparse_top_k"],
)
def test_candidate_count_above_maximum(field):
    with pytest.raises(ValidationError):
        HybridSearchRequest(
            query="attention",
            **{
                field: settings.RETRIEVAL_MAX_TOP_K + 1,
            },
        )


def test_invalid_score_threshold():
    with pytest.raises(ValidationError):
        HybridSearchRequest(
            query="attention",
            score_threshold=1.5,
        )


# --------------------------------------------------
# Candidate merging
# --------------------------------------------------


def test_merge_empty_results():
    candidates = HybridSearchService.merge_candidates(
        [],
        [],
    )

    assert candidates == []


def test_merge_dense_only():
    candidates = HybridSearchService.merge_candidates(
        [
            make_chunk("A", 0.9),
            make_chunk("B", 0.8),
        ],
        [],
    )

    assert len(candidates) == 2

    assert candidates[0].dense_rank == 1
    assert candidates[0].dense_score == 0.9

    assert candidates[0].sparse_rank is None
    assert candidates[0].sparse_score is None


def test_merge_sparse_only():
    candidates = HybridSearchService.merge_candidates(
        [],
        [
            make_chunk("A", 5.0),
            make_chunk("B", 3.0),
        ],
    )

    assert len(candidates) == 2

    assert candidates[0].sparse_rank == 1
    assert candidates[0].sparse_score == 5.0

    assert candidates[0].dense_rank is None
    assert candidates[0].dense_score is None


def test_merge_disjoint_results():
    candidates = HybridSearchService.merge_candidates(
        [make_chunk("A", 0.9)],
        [make_chunk("B", 5.0)],
    )

    assert len(candidates) == 2

    assert {
        candidate.chunk.point_id
        for candidate in candidates
    } == {"A", "B"}


def test_merge_overlapping_results():
    candidates = HybridSearchService.merge_candidates(
        [
            make_chunk("A", 0.9),
            make_chunk("B", 0.8),
        ],
        [
            make_chunk("B", 5.0),
            make_chunk("C", 3.0),
        ],
    )

    assert len(candidates) == 3

    by_id = {
        candidate.chunk.point_id: candidate
        for candidate in candidates
    }

    assert by_id["B"].dense_rank == 2
    assert by_id["B"].dense_score == 0.8

    assert by_id["B"].sparse_rank == 1
    assert by_id["B"].sparse_score == 5.0


def test_merge_fully_overlapping_results():
    candidates = HybridSearchService.merge_candidates(
        [
            make_chunk("A", 0.9),
            make_chunk("B", 0.8),
        ],
        [
            make_chunk("B", 5.0),
            make_chunk("A", 3.0),
        ],
    )

    assert len(candidates) == 2

    assert all(
        candidate.dense_rank is not None
        and candidate.sparse_rank is not None
        for candidate in candidates
    )


def test_duplicate_dense_points():
    candidates = HybridSearchService.merge_candidates(
        [
            make_chunk("A", 0.9),
            make_chunk("A", 0.8),
        ],
        [],
    )

    assert len(candidates) == 1
    assert candidates[0].dense_rank == 1
    assert candidates[0].dense_score == 0.9


def test_duplicate_sparse_points():
    candidates = HybridSearchService.merge_candidates(
        [],
        [
            make_chunk("A", 5.0),
            make_chunk("A", 3.0),
        ],
    )

    assert len(candidates) == 1
    assert candidates[0].sparse_rank == 1
    assert candidates[0].sparse_score == 5.0


def test_metadata_preservation():
    chunk = make_chunk(
        "A",
        0.9,
        document_id="transformer",
        page_number=7,
    )

    candidates = HybridSearchService.merge_candidates(
        [chunk],
        [make_chunk("A", 5.0)],
    )

    result = candidates[0].chunk

    assert result.document_id == "transformer"
    assert result.filename == "transformer.pdf"
    assert result.page_number == 7
    assert result.citation == "transformer.pdf, p. 7"
    assert result.text == chunk.text


def test_original_chunks_are_not_modified():
    dense_chunk = make_chunk("A", 0.9)
    sparse_chunk = make_chunk("A", 5.0)

    HybridSearchService.merge_candidates(
        [dense_chunk],
        [sparse_chunk],
    )

    assert dense_chunk.score == 0.9
    assert sparse_chunk.score == 5.0


def test_zero_and_negative_sparse_scores():
    candidates = HybridSearchService.merge_candidates(
        [],
        [
            make_chunk("A", 0.0),
            make_chunk("B", -0.5),
        ],
    )

    assert len(candidates) == 2
    assert candidates[0].sparse_score == 0.0
    assert candidates[1].sparse_score == -0.5


def test_deterministic_candidate_order():
    dense = [
        make_chunk("A", 0.9),
        make_chunk("B", 0.8),
    ]

    sparse = [
        make_chunk("B", 5.0),
        make_chunk("C", 3.0),
    ]

    first = HybridSearchService.merge_candidates(
        dense,
        sparse,
    )

    second = HybridSearchService.merge_candidates(
        dense,
        sparse,
    )

    assert first == second

    assert [
        candidate.chunk.point_id
        for candidate in first
    ] == ["A", "B", "C"]


# --------------------------------------------------
# Hybrid orchestration
# --------------------------------------------------


def test_hybrid_search_counts(hybrid_service):
    response = hybrid_service.search(
        HybridSearchRequest(query="attention")
    )

    assert response.dense_results == 3
    assert response.sparse_results == 3
    assert response.total_candidates == 4
    assert response.duplicate_candidates == 2
    assert len(response.candidates) == 4


def test_retrieval_method(hybrid_service):
    response = hybrid_service.search(
        HybridSearchRequest(query="attention")
    )

    assert response.retrieval_method == "hybrid"


def test_retrieval_timings(hybrid_service):
    response = hybrid_service.search(
        HybridSearchRequest(query="attention")
    )

    assert response.dense_time_ms == 120.0
    assert response.sparse_time_ms == 80.0
    assert response.retrieval_time_ms >= 0


def test_retrievers_called_once(
    hybrid_service,
    dense_service,
    sparse_service,
):
    hybrid_service.search(
        HybridSearchRequest(query="attention")
    )

    dense_service.search.assert_called_once()
    sparse_service.search.assert_called_once()


def test_request_forwarding(
    hybrid_service,
    dense_service,
    sparse_service,
):
    request = HybridSearchRequest(
        query="multi-head attention",
        document_ids=["document-1", "document-2"],
        top_k=3,
        dense_top_k=10,
        sparse_top_k=15,
        score_threshold=0.45,
    )

    response = hybrid_service.search(request)

    dense_service.search.assert_called_once_with(
        SearchRequest(
            query="multi-head attention",
            document_ids=["document-1", "document-2"],
            top_k=10,
            score_threshold=0.45,
        )
    )

    sparse_service.search.assert_called_once_with(
        SparseSearchRequest(
            query="multi-head attention",
            document_ids=["document-1", "document-2"],
            top_k=15,
        )
    )

    assert response.top_k == 3
    assert response.dense_top_k == 10
    assert response.sparse_top_k == 15


def test_candidate_pool_not_truncated(hybrid_service):
    response = hybrid_service.search(
        HybridSearchRequest(
            query="attention",
            top_k=1,
        )
    )

    assert response.top_k == 1
    assert response.total_candidates == 4


def test_both_retrievers_empty(
    hybrid_service,
    dense_service,
    sparse_service,
):
    dense_service.search.return_value = (
        make_dense_response([])
    )

    sparse_service.search.return_value = (
        make_sparse_response([])
    )

    response = hybrid_service.search(
        HybridSearchRequest(query="unknown")
    )

    assert response.total_candidates == 0
    assert response.duplicate_candidates == 0
    assert response.candidates == []


def test_dense_retriever_empty(
    hybrid_service,
    dense_service,
):
    dense_service.search.return_value = (
        make_dense_response([])
    )

    response = hybrid_service.search(
        HybridSearchRequest(query="attention")
    )

    assert response.dense_results == 0
    assert response.sparse_results == 3
    assert response.total_candidates == 3

    assert all(
        candidate.dense_rank is None
        for candidate in response.candidates
    )


def test_sparse_retriever_empty(
    hybrid_service,
    sparse_service,
):
    sparse_service.search.return_value = (
        make_sparse_response([])
    )

    response = hybrid_service.search(
        HybridSearchRequest(query="attention")
    )

    assert response.dense_results == 3
    assert response.sparse_results == 0
    assert response.total_candidates == 3

    assert all(
        candidate.sparse_rank is None
        for candidate in response.candidates
    )


def test_response_serialization(hybrid_service):
    response = hybrid_service.search(
        HybridSearchRequest(query="attention")
    )

    payload = response.model_dump()

    assert payload["query"] == "attention"
    assert payload["retrieval_method"] == "hybrid"
    assert payload["total_candidates"] == 4
    assert len(payload["candidates"]) == 4


# --------------------------------------------------
# Concurrent execution
# --------------------------------------------------


def test_retrievers_execute_concurrently(
    hybrid_service,
    dense_service,
    sparse_service,
):
    barrier = Barrier(2, timeout=5)

    def dense_search(request):
        barrier.wait()

        return make_dense_response(
            [make_chunk("A", 0.9)]
        )

    def sparse_search(request):
        barrier.wait()

        return make_sparse_response(
            [make_chunk("B", 5.0)]
        )

    dense_service.search.side_effect = dense_search
    sparse_service.search.side_effect = sparse_search

    response = hybrid_service.search(
        HybridSearchRequest(query="attention")
    )

    assert response.total_candidates == 2
    assert response.dense_results == 1
    assert response.sparse_results == 1


# --------------------------------------------------
# Failure handling
# --------------------------------------------------


def test_dense_failure_propagates(
    hybrid_service,
    dense_service,
):
    dense_service.search.side_effect = RuntimeError(
        "Dense retrieval failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Dense retrieval failed",
    ):
        hybrid_service.search(
            HybridSearchRequest(query="attention")
        )


def test_sparse_failure_propagates(
    hybrid_service,
    sparse_service,
):
    sparse_service.search.side_effect = RuntimeError(
        "Sparse retrieval failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Sparse retrieval failed",
    ):
        hybrid_service.search(
            HybridSearchRequest(query="attention")
        )


def test_both_retrievers_fail(
    hybrid_service,
    dense_service,
    sparse_service,
):
    dense_service.search.side_effect = RuntimeError(
        "Dense retrieval failed"
    )

    sparse_service.search.side_effect = RuntimeError(
        "Sparse retrieval failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Dense retrieval failed",
    ):
        hybrid_service.search(
            HybridSearchRequest(query="attention")
        )
