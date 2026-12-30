from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from app.core.config import settings
from app.models.retrieval import (
    FusedCandidate,
    FusedSearchRequest,
    FusedSearchResponse,
    RerankedCandidate,
    RerankedSearchRequest,
    RetrievedChunk,
)
from app.retrieval.cross_encoder import CrossEncoderService
from app.retrieval.fused_search import FusedSearchService
from app.retrieval.reranked_search import RerankedSearchService


def make_candidate(point_id, rank):
    chunk = RetrievedChunk(
        point_id=point_id,
        chunk_id=f"chunk-{point_id}",
        document_id="doc-1",
        filename="research.pdf",
        page_number=rank,
        chunk_index=rank - 1,
        text=f"Research passage {point_id}",
        score=0.85,
        citation=f"research.pdf, p. {rank}",
    )

    contribution = 1 / (60 + rank)

    return FusedCandidate(
        chunk=chunk,
        dense_rank=rank,
        dense_score=0.85,
        sparse_rank=rank,
        sparse_score=4.5,
        dense_contribution=contribution,
        sparse_contribution=contribution,
        rrf_score=2 * contribution,
        fused_rank=rank,
    )


@pytest.fixture
def candidates():
    return [
        make_candidate("A", 1),
        make_candidate("B", 2),
        make_candidate("C", 3),
        make_candidate("D", 4),
    ]


@pytest.fixture
def fused_response(candidates):
    return FusedSearchResponse(
        query="Explain attention.",
        top_k=10,
        rrf_k=60,
        dense_results=4,
        sparse_results=4,
        total_candidates=4,
        duplicate_candidates=4,
        total_results=4,
        dense_time_ms=100,
        sparse_time_ms=80,
        hybrid_time_ms=110,
        fusion_time_ms=0.5,
        retrieval_time_ms=111,
        results=candidates,
    )


@pytest.fixture
def fused_service(fused_response):
    service = Mock(spec=FusedSearchService)
    service.search.return_value = fused_response
    return service


@pytest.fixture
def cross_encoder():
    service = Mock(spec=CrossEncoderService)
    service.model_name = settings.RERANKER_MODEL
    service.score.return_value = [5.0, -2.0, 9.0, 1.0]
    return service


@pytest.fixture
def service(fused_service, cross_encoder):
    return RerankedSearchService(
        fused_service=fused_service,
        cross_encoder=cross_encoder,
    )


@pytest.fixture
def request_data():
    return RerankedSearchRequest(
        query="Explain attention.",
        top_k=3,
        candidate_top_k=10,
        dense_top_k=10,
        sparse_top_k=10,
    )


def test_default_candidate_pool():
    request = RerankedSearchRequest(query="Attention")

    assert (
        request.candidate_top_k
        == settings.RERANKER_CANDIDATE_TOP_K
    )


@pytest.mark.parametrize("value", [0, -1, 21])
def test_invalid_candidate_pool(value):
    with pytest.raises(ValidationError):
        RerankedSearchRequest(
            query="Attention",
            candidate_top_k=value,
        )


def test_candidate_pool_smaller_than_top_k():
    with pytest.raises(ValidationError):
        RerankedSearchRequest(
            query="Attention",
            top_k=5,
            candidate_top_k=3,
        )


def test_candidate_pool_equal_to_top_k():
    request = RerankedSearchRequest(
        query="Attention",
        top_k=5,
        candidate_top_k=5,
    )

    assert request.candidate_top_k == request.top_k


def test_neural_ranking(service, request_data):
    response = service.search(request_data)

    assert [
        candidate.chunk.point_id
        for candidate in response.results
    ] == ["C", "A", "D"]


def test_descending_scores(service, request_data):
    response = service.search(request_data)

    scores = [
        candidate.reranker_score
        for candidate in response.results
    ]

    assert scores == sorted(scores, reverse=True)


def test_consecutive_reranked_ranks(service, request_data):
    response = service.search(request_data)

    assert [
        candidate.reranked_rank
        for candidate in response.results
    ] == [1, 2, 3]


def test_original_fused_ranks_preserved(service, request_data):
    response = service.search(request_data)

    assert [
        candidate.fused_rank
        for candidate in response.results
    ] == [3, 1, 4]


def test_metadata_preserved(service, request_data, candidates):
    response = service.search(request_data)

    original = {
        candidate.chunk.point_id: candidate
        for candidate in candidates
    }

    for result in response.results:
        source = original[result.chunk.point_id]

        assert result.chunk == source.chunk
        assert result.rrf_score == source.rrf_score
        assert result.dense_score == source.dense_score
        assert result.sparse_score == source.sparse_score
        assert result.dense_rank == source.dense_rank
        assert result.sparse_rank == source.sparse_rank


def test_input_candidates_not_mutated(
    service,
    request_data,
    candidates,
):
    original = [
        candidate.model_dump()
        for candidate in candidates
    ]

    service.search(request_data)

    assert [
        candidate.model_dump()
        for candidate in candidates
    ] == original


def test_response_candidate_type(service, request_data):
    response = service.search(request_data)

    assert all(
        isinstance(candidate, RerankedCandidate)
        for candidate in response.results
    )


def test_tie_break_preserves_fused_order(
    service,
    request_data,
    cross_encoder,
):
    cross_encoder.score.return_value = [2.0, 2.0, 2.0, 2.0]

    response = service.search(request_data)

    assert [
        candidate.chunk.point_id
        for candidate in response.results
    ] == ["A", "B", "C"]


@pytest.mark.parametrize("top_k", [1, 2, 3, 4])
def test_final_top_k(service, top_k):
    request = RerankedSearchRequest(
        query="Attention",
        top_k=top_k,
        candidate_top_k=10,
    )

    response = service.search(request)

    assert response.total_results == top_k


def test_top_k_larger_than_available_candidates(service):
    request = RerankedSearchRequest(
        query="Attention",
        top_k=5,
        candidate_top_k=10,
    )

    response = service.search(request)

    assert response.total_results == 4


def test_negative_scores_are_valid(
    service,
    request_data,
    cross_encoder,
):
    cross_encoder.score.return_value = [
        -5.0, -2.0, -9.0, -1.0
    ]

    response = service.search(request_data)

    assert [
        candidate.chunk.point_id
        for candidate in response.results
    ] == ["D", "B", "A"]


def test_fused_request_forwarding(service, fused_service):
    request = RerankedSearchRequest(
        query="Explain positional encoding.",
        document_ids=["doc-1", "doc-2"],
        top_k=3,
        candidate_top_k=15,
        dense_top_k=20,
        sparse_top_k=18,
        score_threshold=0.4,
        rrf_k=30,
    )

    service.search(request)

    fused_service.search.assert_called_once_with(
        FusedSearchRequest(
            query=request.query,
            document_ids=["doc-1", "doc-2"],
            top_k=15,
            dense_top_k=20,
            sparse_top_k=18,
            score_threshold=0.4,
            rrf_k=30,
        )
    )


def test_cross_encoder_receives_all_candidates(
    service,
    request_data,
    cross_encoder,
    candidates,
):
    service.search(request_data)

    cross_encoder.score.assert_called_once_with(
        request_data.query,
        [candidate.chunk.text for candidate in candidates],
    )


def test_response_counts(service, request_data):
    response = service.search(request_data)

    assert response.dense_results == 4
    assert response.sparse_results == 4
    assert response.total_candidates == 4
    assert response.duplicate_candidates == 4
    assert response.reranked_candidates == 4
    assert response.total_results == 3


def test_response_timings(service, request_data):
    response = service.search(request_data)

    assert response.dense_time_ms == 100
    assert response.sparse_time_ms == 80
    assert response.hybrid_time_ms == 110
    assert response.fusion_time_ms == 0.5
    assert response.fused_retrieval_time_ms == 111
    assert response.reranking_time_ms >= 0
    assert response.retrieval_time_ms >= 0


def test_response_method(service, request_data):
    response = service.search(request_data)

    assert response.retrieval_method == "hybrid_rrf_cross_encoder"
    assert response.reranker_model == settings.RERANKER_MODEL


def test_empty_candidates_skip_inference(
    service,
    request_data,
    fused_service,
    fused_response,
    cross_encoder,
):
    fused_service.search.return_value = fused_response.model_copy(
        update={
            "results": [],
            "total_results": 0,
            "total_candidates": 0,
            "dense_results": 0,
            "sparse_results": 0,
            "duplicate_candidates": 0,
        }
    )

    response = service.search(request_data)

    assert response.results == []
    assert response.total_results == 0
    assert response.reranked_candidates == 0

    cross_encoder.score.assert_not_called()


@pytest.mark.parametrize(
    "scores",
    [
        [],
        [1.0],
        [1.0, 2.0, 3.0],
        [1.0, 2.0, 3.0, 4.0, 5.0],
    ],
)
def test_score_count_mismatch(
    service,
    request_data,
    cross_encoder,
    scores,
):
    cross_encoder.score.return_value = scores

    with pytest.raises(ValueError, match="score count"):
        service.search(request_data)


@pytest.mark.parametrize(
    "invalid_score",
    [float("nan"), float("inf"), float("-inf")],
)
def test_non_finite_scores(
    service,
    request_data,
    cross_encoder,
    invalid_score,
):
    cross_encoder.score.return_value = [
        1.0, 2.0, invalid_score, 4.0
    ]

    with pytest.raises(ValueError, match="non-finite"):
        service.search(request_data)


def test_retrieval_failure_propagates(
    service,
    request_data,
    fused_service,
    cross_encoder,
):
    fused_service.search.side_effect = RuntimeError(
        "Retrieval failed"
    )

    with pytest.raises(RuntimeError, match="Retrieval failed"):
        service.search(request_data)

    cross_encoder.score.assert_not_called()


def test_inference_failure_propagates(
    service,
    request_data,
    cross_encoder,
):
    cross_encoder.score.side_effect = RuntimeError(
        "Inference failed"
    )

    with pytest.raises(RuntimeError, match="Inference failed"):
        service.search(request_data)


def test_service_rejects_invalid_constructed_request(service):
    request = RerankedSearchRequest.model_construct(
        query="Attention",
        top_k=5,
        candidate_top_k=2,
    )

    with pytest.raises(ValueError, match="Candidate pool"):
        service.search(request)


def test_json_serialization(service, request_data):
    response = service.search(request_data)

    serialized = response.model_dump_json()

    assert "reranker_score" in serialized
    assert "reranked_rank" in serialized
    assert "rrf_score" in serialized
    assert "citation" in serialized
