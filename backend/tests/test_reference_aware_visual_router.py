from unittest.mock import Mock

import pytest

from app.models.multimodal_rag import MultimodalRAGRequest
from app.models.visual import VisualType
from app.models.visual_retrieval import VisualSearchResponse
from app.multimodal.visual_retrieval_router import (
    VisualRetrievalRouter,
)


@pytest.fixture
def assets(visual_asset_factory):
    return [
        visual_asset_factory(
            number=i,
            label=f"Figure {i}",
        )
        for i in range(1, 5)
    ]


@pytest.fixture
def dependencies(assets, visual_parent_factory):
    dense = Mock()
    sparse = Mock()
    lookup = Mock()

    lookup.lookup.return_value = assets[:2]

    def search(request):
        hits = [
            visual_parent_factory(
                asset,
                rank=rank,
                score=0.9 - rank * 0.1,
            )
            for rank, asset in enumerate(
                assets[1:], start=1
            )
        ][:request.top_k]

        return VisualSearchResponse(
            query=request.query,
            retrieval_method="dense",
            top_k=request.top_k,
            total_child_hits=len(hits),
            total_parent_candidates=len(hits),
            total_results=len(hits),
            retrieval_time_ms=1.0,
            results=hits,
        )

    dense.search.side_effect = search

    def sparse_search(request):
        result = search(request)

        return VisualSearchResponse.model_validate(
            {
                **result.model_dump(),
                "retrieval_method": "bm25",
            }
        )

    sparse.search.side_effect = sparse_search

    router = VisualRetrievalRouter(
        dense_service=dense,
        sparse_service=sparse,
        reference_lookup=lookup,
    )

    return router, dense, sparse, lookup


def make_request(assets, **overrides):
    values = {
        "query": "Compare Figures 1 and 2",
        "document_ids": [assets[0].document_id],
        "visual_top_k": 3,
        "visual_strategy": "dense",
    }

    values.update(overrides)

    return MultimodalRAGRequest(**values)


def test_multiple_exact_references(
    dependencies, assets
):
    router, _, _, _ = dependencies

    response = router.search(
        make_request(assets)
    )

    assert [
        hit.asset for hit in response.results
    ] == assets[:3]

    assert [
        hit.rank for hit in response.results
    ] == [1, 2, 3]


def test_exact_reference_provenance(
    dependencies, assets
):
    router, _, _, _ = dependencies

    response = router.search(
        make_request(assets)
    )

    for hit in response.results[:2]:
        assert hit.exact_reference is True
        assert hit.score is None

    assert response.results[2].exact_reference is False
    assert response.results[2].score is not None


def test_no_duplicate_assets(
    dependencies, assets
):
    router, _, _, _ = dependencies

    response = router.search(
        make_request(assets)
    )

    ids = [
        hit.asset.asset_id
        for hit in response.results
    ]

    assert len(ids) == len(set(ids))


def test_semantic_query_skips_lookup(
    dependencies, assets
):
    router, _, _, lookup = dependencies

    response = router.search(
        make_request(
            assets,
            query="Explain attention mechanisms",
        )
    )

    lookup.lookup.assert_not_called()

    assert [
        hit.asset for hit in response.results
    ] == assets[1:]


def test_unscoped_query_skips_exact_lookup(
    dependencies, assets
):
    router, _, _, lookup = dependencies

    router.search(
        make_request(
            assets,
            document_ids=[],
        )
    )

    lookup.lookup.assert_not_called()


def test_missing_reference_preserves_ranked_results(
    dependencies, assets
):
    router, _, _, lookup = dependencies

    lookup.lookup.return_value = []

    response = router.search(
        make_request(
            assets,
            query="Explain Figure 99",
        )
    )

    assert [
        hit.asset for hit in response.results
    ] == assets[1:]

    assert not any(
        hit.exact_reference
        for hit in response.results
    )


def test_reference_lookup_receives_scope(
    dependencies, assets
):
    router, _, _, lookup = dependencies

    router.search(
        make_request(
            assets,
            visual_types=[VisualType.FIGURE],
        )
    )

    kwargs = lookup.lookup.call_args.kwargs

    assert kwargs["document_ids"] == [
        assets[0].document_id
    ]

    assert kwargs["visual_types"] == [
        VisualType.FIGURE
    ]

    assert [
        reference.label
        for reference in kwargs["references"]
    ] == ["Figure 1", "Figure 2"]


def test_top_k_is_preserved(
    dependencies, assets
):
    router, _, _, _ = dependencies

    response = router.search(
        make_request(
            assets,
            visual_top_k=1,
        )
    )

    assert response.total_results == 1
    assert response.results[0].asset == assets[0]


def test_exact_reference_scope_violation(
    dependencies, assets
):
    router, _, _, lookup = dependencies

    lookup.lookup.return_value = [
        assets[0].model_copy(
            update={"document_id": "f" * 64}
        )
    ]

    with pytest.raises(
        ValueError,
        match="escaped document scope",
    ):
        router.search(make_request(assets))


def test_exact_reference_type_violation(
    dependencies, assets
):
    router, _, _, lookup = dependencies

    lookup.lookup.return_value = [
        assets[0].model_copy(
            update={"visual_type": VisualType.TABLE}
        )
    ]

    with pytest.raises(
        ValueError,
        match="escaped type filter",
    ):
        router.search(
            make_request(
                assets,
                visual_types=[VisualType.FIGURE],
            )
        )


def test_candidate_accounting(
    dependencies, assets
):
    router, _, _, _ = dependencies

    response = router.search(
        make_request(assets)
    )

    assert response.total_candidates == 4
    assert response.total_results == 3
