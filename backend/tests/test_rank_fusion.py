from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from app.core.config import settings
from app.models.retrieval import (
    FusedCandidate,
    FusedSearchRequest,
    HybridCandidate,
    HybridSearchRequest,
    HybridSearchResponse,
    RetrievedChunk,
)
from app.retrieval.fused_search import FusedSearchService
from app.retrieval.hybrid_search import HybridSearchService
from app.retrieval.rank_fusion import ReciprocalRankFusion

# ---------------------------------------------------------
# Test helpers
# ---------------------------------------------------------


def make_chunk(
    point_id: str,
    score: float = 0.85,
) -> RetrievedChunk:
    return RetrievedChunk(
        point_id=point_id,
        chunk_id=f"chunk-{point_id}",
        document_id="document-1",
        filename="research.pdf",
        page_number=4,
        chunk_index=2,
        text=f"Research evidence {point_id}",
        score=score,
        citation="research.pdf, p. 4",
    )


def make_candidate(
    point_id: str,
    dense_rank: int | None = None,
    sparse_rank: int | None = None,
    dense_score: float = 0.85,
    sparse_score: float = 4.5,
) -> HybridCandidate:
    return HybridCandidate(
        chunk=make_chunk(
            point_id,
            dense_score if dense_rank is not None else sparse_score,
        ),
        dense_rank=dense_rank,
        dense_score=(
            dense_score if dense_rank is not None else None
        ),
        sparse_rank=sparse_rank,
        sparse_score=(
            sparse_score if sparse_rank is not None else None
        ),
    )


@pytest.fixture
def candidates():
    return [
        make_candidate("A", dense_rank=1, sparse_rank=2),
        make_candidate("B", dense_rank=2),
        make_candidate("C", dense_rank=3, sparse_rank=1),
        make_candidate("D", sparse_rank=3),
    ]


@pytest.fixture
def fusion():
    return ReciprocalRankFusion(k=60)


@pytest.fixture
def hybrid_response(candidates):
    return HybridSearchResponse(
        query="Explain attention",
        top_k=3,
        dense_top_k=10,
        sparse_top_k=10,
        dense_results=3,
        sparse_results=3,
        total_candidates=4,
        duplicate_candidates=2,
        dense_time_ms=120.0,
        sparse_time_ms=80.0,
        retrieval_time_ms=125.0,
        candidates=candidates,
    )


@pytest.fixture
def hybrid_service(hybrid_response):
    service = Mock(spec=HybridSearchService)
    service.search.return_value = hybrid_response
    return service


# ---------------------------------------------------------
# Configuration and request validation
# ---------------------------------------------------------


def test_default_rrf_constant():
    fusion = ReciprocalRankFusion()

    assert fusion.k == settings.RRF_K


@pytest.mark.parametrize("k", [1, 10, 60, 100])
def test_valid_rrf_constants(k):
    fusion = ReciprocalRankFusion(k=k)

    assert fusion.k == k


@pytest.mark.parametrize(
    "k",
    [0, -1, -60, 1.5, "60", True, None],
)
def test_invalid_rrf_constants(k):
    with pytest.raises(ValueError):
        ReciprocalRankFusion(k=k)


def test_default_request_constant():
    request = FusedSearchRequest(
        query="Explain attention",
    )

    assert request.rrf_k == settings.RRF_K


def test_custom_request_constant():
    request = FusedSearchRequest(
        query="Explain attention",
        rrf_k=20,
    )

    assert request.rrf_k == 20


@pytest.mark.parametrize("k", [0, -1, -60])
def test_invalid_request_constant(k):
    with pytest.raises(ValidationError):
        FusedSearchRequest(
            query="Explain attention",
            rrf_k=k,
        )


# ---------------------------------------------------------
# Mathematical correctness
# ---------------------------------------------------------


@pytest.mark.parametrize("rank", [1, 2, 3, 10, 20])
def test_reciprocal_contribution(fusion, rank):
    assert fusion.contribution(rank) == pytest.approx(
        1 / (60 + rank)
    )


def test_missing_rank_contribution(fusion):
    assert fusion.contribution(None) == 0.0


@pytest.mark.parametrize(
    "rank",
    [0, -1, 1.5, "1", True],
)
def test_invalid_rank(fusion, rank):
    with pytest.raises(ValueError):
        fusion.contribution(rank)


def test_higher_rank_has_larger_contribution(fusion):
    assert fusion.contribution(1) > fusion.contribution(2)
    assert fusion.contribution(2) > fusion.contribution(10)


def test_custom_constant_changes_contribution():
    first = ReciprocalRankFusion(k=10)
    second = ReciprocalRankFusion(k=60)

    assert first.contribution(1) > second.contribution(1)


def test_dense_only_candidate(fusion):
    candidate = make_candidate("A", dense_rank=1)

    result = fusion.fuse([candidate], top_k=1)[0]

    assert result.dense_contribution == pytest.approx(1 / 61)
    assert result.sparse_contribution == 0.0
    assert result.rrf_score == pytest.approx(1 / 61)


def test_sparse_only_candidate(fusion):
    candidate = make_candidate("A", sparse_rank=2)

    result = fusion.fuse([candidate], top_k=1)[0]

    assert result.dense_contribution == 0.0
    assert result.sparse_contribution == pytest.approx(1 / 62)
    assert result.rrf_score == pytest.approx(1 / 62)


def test_candidate_found_by_both_retrievers(fusion):
    candidate = make_candidate(
        "A",
        dense_rank=1,
        sparse_rank=2,
    )

    result = fusion.fuse([candidate], top_k=1)[0]

    assert result.rrf_score == pytest.approx(
        1 / 61 + 1 / 62
    )


def test_score_equals_sum_of_contributions(
    fusion,
    candidates,
):
    results = fusion.fuse(candidates, top_k=4)

    for result in results:
        assert result.rrf_score == pytest.approx(
            result.dense_contribution
            + result.sparse_contribution
        )


# ---------------------------------------------------------
# Ranking correctness
# ---------------------------------------------------------


def test_expected_fused_ranking(fusion, candidates):
    results = fusion.fuse(candidates, top_k=4)

    assert [
        result.chunk.point_id for result in results
    ] == ["A", "C", "B", "D"]


def test_scores_are_descending(fusion, candidates):
    results = fusion.fuse(candidates, top_k=4)

    scores = [result.rrf_score for result in results]

    assert scores == sorted(scores, reverse=True)


def test_fused_ranks_are_consecutive(fusion, candidates):
    results = fusion.fuse(candidates, top_k=4)

    assert [
        result.fused_rank for result in results
    ] == [1, 2, 3, 4]


def test_equal_scores_use_point_id_tie_breaker(fusion):
    candidates = [
        make_candidate("Z", dense_rank=1, sparse_rank=2),
        make_candidate("A", dense_rank=2, sparse_rank=1),
    ]

    results = fusion.fuse(candidates, top_k=2)

    assert results[0].rrf_score == pytest.approx(
        results[1].rrf_score
    )

    assert [
        result.chunk.point_id for result in results
    ] == ["A", "Z"]


def test_input_order_does_not_change_ranking(
    fusion,
    candidates,
):
    first = fusion.fuse(candidates, top_k=4)

    second = fusion.fuse(
        list(reversed(candidates)),
        top_k=4,
    )

    assert first == second


def test_raw_scores_do_not_influence_rrf(fusion):
    first = make_candidate(
        "A",
        dense_rank=1,
        sparse_rank=2,
        dense_score=0.99,
        sparse_score=100.0,
    )

    second = make_candidate(
        "A",
        dense_rank=1,
        sparse_rank=2,
        dense_score=0.31,
        sparse_score=-0.5,
    )

    first_result = fusion.fuse([first], top_k=1)[0]
    second_result = fusion.fuse([second], top_k=1)[0]

    assert first_result.rrf_score == second_result.rrf_score


def test_negative_bm25_score_is_preserved(fusion):
    candidate = make_candidate(
        "A",
        sparse_rank=1,
        sparse_score=-0.25,
    )

    result = fusion.fuse([candidate], top_k=1)[0]

    assert result.sparse_score == -0.25
    assert result.rrf_score == pytest.approx(1 / 61)


# ---------------------------------------------------------
# Top K and empty results
# ---------------------------------------------------------


@pytest.mark.parametrize("top_k", [1, 2, 3, 4])
def test_top_k_selection(fusion, candidates, top_k):
    results = fusion.fuse(candidates, top_k=top_k)

    assert len(results) == top_k


def test_top_k_larger_than_candidate_pool(
    fusion,
    candidates,
):
    results = fusion.fuse(candidates, top_k=20)

    assert len(results) == 4


def test_empty_candidate_pool(fusion):
    assert fusion.fuse([], top_k=5) == []


@pytest.mark.parametrize(
    "top_k",
    [0, -1, 1.5, "5", True],
)
def test_invalid_top_k(fusion, candidates, top_k):
    with pytest.raises(ValueError):
        fusion.fuse(candidates, top_k=top_k)


# ---------------------------------------------------------
# Data integrity and error handling
# ---------------------------------------------------------


def test_original_candidate_is_not_modified(
    fusion,
    candidates,
):
    original = [
        candidate.model_dump()
        for candidate in candidates
    ]

    fusion.fuse(candidates, top_k=4)

    assert [
        candidate.model_dump()
        for candidate in candidates
    ] == original


def test_original_retrieval_metadata_preserved(fusion):
    candidate = make_candidate(
        "A",
        dense_rank=2,
        sparse_rank=3,
        dense_score=0.78,
        sparse_score=6.25,
    )

    result = fusion.fuse([candidate], top_k=1)[0]

    assert result.chunk == candidate.chunk
    assert result.dense_rank == 2
    assert result.sparse_rank == 3
    assert result.dense_score == 0.78
    assert result.sparse_score == 6.25


def test_citation_metadata_preserved(fusion):
    candidate = make_candidate("A", dense_rank=1)

    result = fusion.fuse([candidate], top_k=1)[0]

    assert result.chunk.filename == "research.pdf"
    assert result.chunk.page_number == 4
    assert result.chunk.citation == "research.pdf, p. 4"
    assert result.chunk.document_id == "document-1"


def test_fusion_returns_correct_model(fusion):
    candidate = make_candidate("A", dense_rank=1)

    result = fusion.fuse([candidate], top_k=1)[0]

    assert isinstance(result, FusedCandidate)


def test_duplicate_candidates_are_rejected(fusion):
    candidates = [
        make_candidate("A", dense_rank=1),
        make_candidate("A", sparse_rank=1),
    ]

    with pytest.raises(
        ValueError,
        match="Duplicate hybrid candidate",
    ):
        fusion.fuse(candidates, top_k=2)


def test_candidate_without_ranks_is_rejected(fusion):
    candidate = make_candidate("A")

    with pytest.raises(
        ValueError,
        match="at least one retrieval rank",
    ):
        fusion.fuse([candidate], top_k=1)


# ---------------------------------------------------------
# Fused retrieval service integration
# ---------------------------------------------------------


def test_fused_service_returns_ranked_results(hybrid_service):
    service = FusedSearchService(
        hybrid_service=hybrid_service,
    )

    response = service.search(
        FusedSearchRequest(
            query="Explain attention",
            top_k=3,
        )
    )

    assert response.total_results == 3

    assert [
        result.chunk.point_id
        for result in response.results
    ] == ["A", "C", "B"]


def test_fused_service_calls_hybrid_once(hybrid_service):
    service = FusedSearchService(
        hybrid_service=hybrid_service,
    )

    service.search(
        FusedSearchRequest(query="Explain attention")
    )

    hybrid_service.search.assert_called_once()


def test_fused_service_forwards_request_parameters(
    hybrid_service,
):
    service = FusedSearchService(
        hybrid_service=hybrid_service,
    )

    request = FusedSearchRequest(
        query="Explain attention",
        document_ids=["document-1", "document-2"],
        top_k=3,
        dense_top_k=10,
        sparse_top_k=15,
        score_threshold=0.45,
        rrf_k=20,
    )

    service.search(request)

    forwarded = hybrid_service.search.call_args.args[0]

    assert type(forwarded) is HybridSearchRequest
    assert forwarded.query == request.query
    assert forwarded.document_ids == request.document_ids
    assert forwarded.top_k == 3
    assert forwarded.dense_top_k == 10
    assert forwarded.sparse_top_k == 15
    assert forwarded.score_threshold == 0.45


def test_fused_service_uses_custom_rrf_constant(
    hybrid_service,
):
    service = FusedSearchService(
        hybrid_service=hybrid_service,
    )

    response = service.search(
        FusedSearchRequest(
            query="Explain attention",
            rrf_k=20,
        )
    )

    assert response.rrf_k == 20

    assert response.results[0].rrf_score == pytest.approx(
        1 / 21 + 1 / 22
    )


def test_fused_service_preserves_retrieval_counts(
    hybrid_service,
):
    service = FusedSearchService(
        hybrid_service=hybrid_service,
    )

    response = service.search(
        FusedSearchRequest(
            query="Explain attention",
            top_k=2,
        )
    )

    assert response.dense_results == 3
    assert response.sparse_results == 3
    assert response.total_candidates == 4
    assert response.duplicate_candidates == 2
    assert response.total_results == 2


def test_fused_service_preserves_timing_metadata(
    hybrid_service,
):
    service = FusedSearchService(
        hybrid_service=hybrid_service,
    )

    response = service.search(
        FusedSearchRequest(query="Explain attention")
    )

    assert response.dense_time_ms == 120.0
    assert response.sparse_time_ms == 80.0
    assert response.hybrid_time_ms == 125.0
    assert response.fusion_time_ms >= 0
    assert response.retrieval_time_ms >= 0


def test_fused_service_retrieval_method(hybrid_service):
    service = FusedSearchService(
        hybrid_service=hybrid_service,
    )

    response = service.search(
        FusedSearchRequest(query="Explain attention")
    )

    assert response.retrieval_method == "hybrid_rrf"


def test_fused_service_handles_empty_results(
    hybrid_service,
    hybrid_response,
):
    hybrid_service.search.return_value = (
        hybrid_response.model_copy(
            update={
                "candidates": [],
                "dense_results": 0,
                "sparse_results": 0,
                "total_candidates": 0,
                "duplicate_candidates": 0,
            }
        )
    )

    service = FusedSearchService(
        hybrid_service=hybrid_service,
    )

    response = service.search(
        FusedSearchRequest(query="Unknown keyword")
    )

    assert response.total_results == 0
    assert response.total_candidates == 0
    assert response.results == []


def test_fused_service_propagates_retrieval_failure(
    hybrid_service,
):
    hybrid_service.search.side_effect = RuntimeError(
        "Retrieval unavailable"
    )

    service = FusedSearchService(
        hybrid_service=hybrid_service,
    )

    with pytest.raises(
        RuntimeError,
        match="Retrieval unavailable",
    ):
        service.search(
            FusedSearchRequest(query="Explain attention")
        )


def test_fused_response_json_serialization(hybrid_service):
    service = FusedSearchService(
        hybrid_service=hybrid_service,
    )

    response = service.search(
        FusedSearchRequest(query="Explain attention")
    )

    serialized = response.model_dump(mode="json")

    assert serialized["retrieval_method"] == "hybrid_rrf"
    assert serialized["results"][0]["fused_rank"] == 1
    assert serialized["results"][0]["rrf_score"] > 0
    assert (
        serialized["results"][0]["chunk"]["filename"]
        == "research.pdf"
    )
