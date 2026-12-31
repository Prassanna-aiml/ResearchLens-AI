from threading import Barrier
from unittest.mock import Mock, patch

import pytest

from app.models.visual import VisualType
from app.models.visual_retrieval import (
    VisualHybridSearchRequest,
    VisualSearchRequest,
    VisualSearchResponse,
)
from app.multimodal.visual_hybrid_search import (
    VisualHybridSearchService,
)

MODULE = "app.multimodal.visual_hybrid_search"


@pytest.fixture
def request_data():
    return VisualHybridSearchRequest(
        query="Transformer architecture",
        top_k=3,
        parent_candidate_top_k=5,
        candidate_top_k=10,
        score_threshold=0.2,
    )


@pytest.fixture
def response_factory():
    def create(
        hits,
        query="Transformer architecture",
        method="visual_dense",
        elapsed=10.0,
    ):
        return VisualSearchResponse(
            query=query,
            retrieval_method=method,
            top_k=5,
            total_child_hits=len(hits),
            total_parent_candidates=len(hits),
            total_results=len(hits),
            retrieval_time_ms=elapsed,
            results=hits,
        )

    return create


@pytest.fixture
def engines(response_factory):
    dense = Mock()
    sparse = Mock()

    dense.search.return_value = response_factory([])
    sparse.search.return_value = response_factory(
        [], method="visual_bm25"
    )

    return dense, sparse


@pytest.fixture
def service(engines):
    dense, sparse = engines

    return VisualHybridSearchService(
        dense_service=dense,
        sparse_service=sparse,
    )


def test_injected_dependencies(engines):
    dense, sparse = engines

    with patch(f"{MODULE}.VisualVectorStore") as store:
        service = VisualHybridSearchService(
            dense_service=dense,
            sparse_service=sparse,
        )

    assert service.dense_service is dense
    assert service.sparse_service is sparse
    store.assert_not_called()


def test_default_dependencies_share_store():
    with (
        patch(f"{MODULE}.VisualVectorStore") as store,
        patch(f"{MODULE}.VisualDenseSearchService") as dense,
        patch(f"{MODULE}.VisualSparseSearchService") as sparse,
    ):
        service = VisualHybridSearchService()

        store.assert_called_once_with()
        dense.assert_called_once_with(
            vector_store=store.return_value
        )
        sparse.assert_called_once_with(
            vector_store=store.return_value
        )

        assert service.dense_service is dense.return_value
        assert service.sparse_service is sparse.return_value


@pytest.mark.parametrize("missing", ["dense", "sparse"])
def test_partial_dependency_initialization(missing):
    supplied = Mock()
    store = Mock()

    with (
        patch(f"{MODULE}.VisualVectorStore") as constructor,
        patch(f"{MODULE}.VisualDenseSearchService") as dense,
        patch(f"{MODULE}.VisualSparseSearchService") as sparse,
    ):
        service = VisualHybridSearchService(
            dense_service=None if missing == "dense" else supplied,
            sparse_service=None if missing == "sparse" else supplied,
            vector_store=store,
        )

        constructor.assert_not_called()

        if missing == "dense":
            dense.assert_called_once_with(vector_store=store)
            sparse.assert_not_called()
            assert service.sparse_service is supplied
        else:
            sparse.assert_called_once_with(vector_store=store)
            dense.assert_not_called()
            assert service.dense_service is supplied


def test_request_forwarding(service, engines):
    request = VisualHybridSearchRequest(
        query="Attention mechanism",
        document_ids=["d" * 64],
        visual_types=[VisualType.FIGURE],
        top_k=2,
        parent_candidate_top_k=7,
        candidate_top_k=15,
        score_threshold=0.45,
        rrf_k=25,
    )

    service.search(request)

    expected = VisualSearchRequest(
        query=request.query,
        document_ids=request.document_ids,
        visual_types=request.visual_types,
        top_k=7,
        candidate_top_k=15,
        score_threshold=0.45,
    )

    for engine in engines:
        engine.search.assert_called_once_with(expected)


def test_empty_results(service, request_data):
    result = service.search(request_data)

    assert result.query == request_data.query
    assert result.retrieval_method == "visual_hybrid_rrf"
    assert result.total_results == 0
    assert result.total_parent_candidates == 0
    assert result.shared_parents == 0
    assert result.dense_child_hits == 0
    assert result.sparse_child_hits == 0
    assert result.results == []


def test_shared_parent_fusion(
    service,
    engines,
    request_data,
    response_factory,
    visual_asset_factory,
    visual_parent_factory,
):
    a = visual_asset_factory(1)
    b = visual_asset_factory(2)
    c = visual_asset_factory(3)

    dense_hits = [
        visual_parent_factory(a, rank=1),
        visual_parent_factory(b, rank=2),
    ]

    sparse_hits = [
        visual_parent_factory(b, rank=1),
        visual_parent_factory(c, rank=2),
    ]

    engines[0].search.return_value = response_factory(
        dense_hits
    )
    engines[1].search.return_value = response_factory(
        sparse_hits
    )

    result = service.search(request_data)

    assert result.shared_parents == 1
    assert result.total_parent_candidates == 3
    assert result.total_results == 3
    assert result.dense_parent_results == 2
    assert result.sparse_parent_results == 2
    assert result.dense_child_hits == 2
    assert result.sparse_child_hits == 2

    assert result.results[0].asset == b
    assert result.results[0].dense_hit == dense_hits[1]
    assert result.results[0].sparse_hit == sparse_hits[0]

    assert result.results[0].rrf_score == pytest.approx(
        1 / 62 + 1 / 61
    )

    assert [hit.fused_rank for hit in result.results] == [
        1, 2, 3
    ]


@pytest.mark.parametrize("engine_index", [0, 1])
def test_single_engine_results(
    engine_index,
    service,
    engines,
    request_data,
    response_factory,
    visual_asset_factory,
    visual_parent_factory,
):
    asset = visual_asset_factory()
    parent = visual_parent_factory(asset)

    engines[engine_index].search.return_value = (
        response_factory([parent])
    )

    result = service.search(request_data)
    hit = result.results[0]

    assert result.total_results == 1
    assert result.shared_parents == 0
    assert hit.asset == asset
    assert hit.rrf_score == pytest.approx(1 / 61)

    if engine_index == 0:
        assert hit.dense_hit == parent
        assert hit.sparse_hit is None
        assert hit.sparse_contribution == 0
    else:
        assert hit.sparse_hit == parent
        assert hit.dense_hit is None
        assert hit.dense_contribution == 0


def test_final_limit_and_custom_rrf(
    service,
    engines,
    request_data,
    response_factory,
    visual_asset_factory,
    visual_parent_factory,
):
    hits = [
        visual_parent_factory(
            visual_asset_factory(i), rank=i
        )
        for i in range(1, 6)
    ]

    engines[0].search.return_value = response_factory(hits)
    engines[1].search.return_value = response_factory(hits)

    request = request_data.model_copy(
        update={"top_k": 2, "rrf_k": 10}
    )

    result = service.search(request)

    assert result.total_parent_candidates == 5
    assert result.shared_parents == 5
    assert result.total_results == 2
    assert result.rrf_k == 10
    assert result.results[0].rrf_score == pytest.approx(
        2 / 11
    )
    assert result.results[1].rrf_score == pytest.approx(
        2 / 12
    )


def test_concurrent_execution(
    service,
    engines,
    request_data,
    response_factory,
):
    barrier = Barrier(2, timeout=5)

    def search(request):
        barrier.wait()
        return response_factory([], query=request.query)

    for engine in engines:
        engine.search.side_effect = search

    result = service.search(request_data)

    assert result.total_results == 0

    for engine in engines:
        engine.search.assert_called_once()


@pytest.mark.parametrize("engine_index", [0, 1])
def test_retrieval_failure_propagates(
    engine_index,
    service,
    engines,
    request_data,
):
    engines[engine_index].search.side_effect = RuntimeError(
        "Retrieval unavailable"
    )

    with pytest.raises(
        RuntimeError, match="Retrieval unavailable"
    ):
        service.search(request_data)


def test_invalid_ranking_propagates(
    service,
    engines,
    request_data,
    response_factory,
    visual_asset_factory,
    visual_parent_factory,
):
    hit = visual_parent_factory(
        visual_asset_factory(), rank=2
    )

    engines[0].search.return_value = response_factory([hit])

    with pytest.raises(
        ValueError, match="Invalid parent ranking sequence"
    ):
        service.search(request_data)


def test_timing_metrics(
    service,
    engines,
    request_data,
    response_factory,
):
    engines[0].search.return_value = response_factory(
        [], elapsed=12.5
    )
    engines[1].search.return_value = response_factory(
        [], elapsed=18.75
    )

    result = service.search(request_data)

    assert result.dense_time_ms == 12.5
    assert result.sparse_time_ms == 18.75
    assert result.fusion_time_ms >= 0
    assert result.retrieval_time_ms >= 0
