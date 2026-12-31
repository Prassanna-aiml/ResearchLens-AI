from unittest.mock import Mock, patch

import pytest

from app.models.multimodal_rag import MultimodalRAGRequest
from app.models.visual import VisualType
from app.models.visual_retrieval import VisualSearchResponse
from app.multimodal.visual_hybrid_search import (
    VisualHybridSearchService,
)
from app.multimodal.visual_retrieval_router import (
    VisualRetrievalRouter,
)

MODULE = "app.multimodal.visual_retrieval_router"


@pytest.fixture
def parent(visual_asset_factory, visual_parent_factory):
    return visual_parent_factory(visual_asset_factory())


@pytest.fixture
def engines(parent):
    dense = Mock()
    sparse = Mock()

    for engine, method in (
        (dense, "visual_dense"),
        (sparse, "visual_bm25"),
    ):
        engine.search.return_value = VisualSearchResponse(
            query="Transformer architecture",
            retrieval_method=method,
            top_k=5,
            total_child_hits=1,
            total_parent_candidates=1,
            total_results=1,
            retrieval_time_ms=10,
            results=[parent],
        )

    return dense, sparse


@pytest.fixture
def router(engines):
    dense, sparse = engines

    return VisualRetrievalRouter(
        dense_service=dense,
        sparse_service=sparse,
    )


def test_lazy_initialization_and_service_reuse():
    with (
        patch(f"{MODULE}.VisualVectorStore") as store,
        patch(f"{MODULE}.VisualDenseSearchService") as dense,
        patch(f"{MODULE}.VisualSparseSearchService") as sparse,
        patch(f"{MODULE}.VisualHybridSearchService") as hybrid,
    ):
        router = VisualRetrievalRouter()

        store.assert_not_called()
        dense.assert_not_called()
        sparse.assert_not_called()
        hybrid.assert_not_called()

        assert router.get_dense_service() is dense.return_value
        assert router.get_dense_service() is dense.return_value

        assert router.get_sparse_service() is sparse.return_value
        assert router.get_sparse_service() is sparse.return_value

        assert router.get_hybrid_service() is hybrid.return_value
        assert router.get_hybrid_service() is hybrid.return_value

        store.assert_called_once_with()

        dense.assert_called_once_with(
            vector_store=store.return_value
        )
        sparse.assert_called_once_with(
            vector_store=store.return_value
        )
        hybrid.assert_called_once_with(
            dense_service=dense.return_value,
            sparse_service=sparse.return_value,
        )


def test_injected_hybrid_service():
    hybrid = Mock()

    router = VisualRetrievalRouter(hybrid_service=hybrid)

    assert router.get_hybrid_service() is hybrid


@pytest.mark.parametrize(
    "strategy,engine_index",
    [("dense", 0), ("bm25", 1)],
)
def test_single_strategy_routing(
    strategy,
    engine_index,
    router,
    engines,
    parent,
):
    request = MultimodalRAGRequest(
        query="Transformer architecture",
        visual_strategy=strategy,
        visual_top_k=2,
        visual_candidate_top_k=10,
        visual_score_threshold=0.25,
        document_ids=[parent.asset.document_id],
        visual_types=[VisualType.FIGURE],
    )

    response = router.search(request)

    assert response.strategy == strategy
    assert response.total_results == 1
    assert response.total_candidates == 1
    assert response.top_k == 2
    assert response.retrieval_time_ms >= 0

    hit = response.results[0]

    assert hit.asset == parent.asset
    assert hit.rank == 1
    assert hit.score == parent.score

    if strategy == "dense":
        assert hit.dense_hit == parent
        assert hit.sparse_hit is None
    else:
        assert hit.sparse_hit == parent
        assert hit.dense_hit is None

    selected = engines[engine_index]
    other = engines[1 - engine_index]

    selected.search.assert_called_once()
    other.search.assert_not_called()

    forwarded = selected.search.call_args.args[0]

    assert forwarded.query == request.query
    assert forwarded.document_ids == request.document_ids
    assert forwarded.visual_types == request.visual_types
    assert forwarded.top_k == 2
    assert forwarded.candidate_top_k == 10
    assert forwarded.score_threshold == 0.25


@pytest.mark.parametrize("candidate_pool", [5, 40])
def test_hybrid_router_integration(
    candidate_pool,
    router,
    engines,
    parent,
):
    request = MultimodalRAGRequest(
        query="Transformer architecture",
        visual_strategy="hybrid_rrf",
        visual_top_k=2,
        visual_candidate_top_k=candidate_pool,
    )

    response = router.search(request)

    assert isinstance(
        router.get_hybrid_service(),
        VisualHybridSearchService,
    )

    assert response.strategy == "hybrid_rrf"
    assert response.total_results == 1
    assert response.total_candidates == 1

    hit = response.results[0]

    assert hit.asset == parent.asset
    assert hit.dense_hit == parent
    assert hit.sparse_hit == parent
    assert hit.rank == 1
    assert hit.rrf_score == pytest.approx(2 / 61)
    assert hit.score == hit.rrf_score

    for engine in engines:
        forwarded = engine.search.call_args.args[0]
        assert forwarded.top_k == min(20, candidate_pool)
        assert forwarded.candidate_top_k == candidate_pool


def test_document_scope_violation(router):
    request = MultimodalRAGRequest(
        query="Transformer architecture",
        visual_strategy="dense",
        document_ids=["x" * 64],
    )

    with pytest.raises(
        ValueError, match="escaped document scope"
    ):
        router.search(request)


def test_visual_type_scope_violation(router):
    request = MultimodalRAGRequest(
        query="Transformer architecture",
        visual_strategy="bm25",
        visual_types=[VisualType.TABLE],
    )

    with pytest.raises(
        ValueError, match="escaped type filter"
    ):
        router.search(request)


def test_query_mismatch(router):
    request = MultimodalRAGRequest(
        query="Different question",
        visual_strategy="dense",
    )

    with pytest.raises(
        ValueError, match="query mismatch"
    ):
        router.search(request)


def test_unsupported_strategy(router):
    request = MultimodalRAGRequest(
        query="Transformer architecture",
    ).model_copy(
        update={"visual_strategy": "unsupported"}
    )

    with pytest.raises(
        ValueError, match="Unsupported visual strategy"
    ):
        router.search(request)


@pytest.mark.parametrize(
    "strategy", ["dense", "bm25", "hybrid_rrf"]
)
def test_empty_retrieval(strategy, router, engines):
    for engine in engines:
        engine.search.return_value = VisualSearchResponse(
            query="Transformer architecture",
            retrieval_method="empty",
            top_k=5,
            total_child_hits=0,
            total_parent_candidates=0,
            total_results=0,
            retrieval_time_ms=0,
            results=[],
        )

    response = router.search(
        MultimodalRAGRequest(
            query="Transformer architecture",
            visual_strategy=strategy,
        )
    )

    assert response.total_results == 0
    assert response.total_candidates == 0
    assert response.results == []


def test_engine_failure_propagates(router, engines):
    engines[0].search.side_effect = RuntimeError(
        "Vector database unavailable"
    )

    with pytest.raises(
        RuntimeError, match="Vector database unavailable"
    ):
        router.search(
            MultimodalRAGRequest(
                query="Transformer architecture",
                visual_strategy="dense",
            )
        )
