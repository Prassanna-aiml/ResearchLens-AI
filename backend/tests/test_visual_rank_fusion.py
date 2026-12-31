import pytest

from app.multimodal.visual_rank_fusion import VisualRankFusion


def test_empty_rankings():
    assert VisualRankFusion().fuse([], [], 5) == []


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5, "5", None])
def test_invalid_top_k(top_k):
    with pytest.raises(
        ValueError,
        match="top_k must be a positive integer",
    ):
        VisualRankFusion().fuse([], [], top_k)


def test_dense_only(
    visual_asset_factory,
    visual_parent_factory,
):
    parent = visual_parent_factory(
        visual_asset_factory()
    )

    result = VisualRankFusion().fuse(
        [parent], [], 5
    )[0]

    assert result.dense_hit == parent
    assert result.sparse_hit is None
    assert result.dense_contribution == pytest.approx(1 / 61)
    assert result.sparse_contribution == 0
    assert result.rrf_score == pytest.approx(1 / 61)
    assert result.fused_rank == 1


def test_sparse_only(
    visual_asset_factory,
    visual_parent_factory,
):
    parent = visual_parent_factory(
        visual_asset_factory()
    )

    result = VisualRankFusion().fuse(
        [], [parent], 5
    )[0]

    assert result.dense_hit is None
    assert result.sparse_hit == parent
    assert result.dense_contribution == 0
    assert result.sparse_contribution == pytest.approx(1 / 61)
    assert result.rrf_score == pytest.approx(1 / 61)


def test_shared_parent_combines_contributions(
    visual_asset_factory,
    visual_parent_factory,
):
    asset = visual_asset_factory()

    dense = visual_parent_factory(
        asset, score=0.9
    )

    sparse = visual_parent_factory(
        asset, score=12.0
    )

    results = VisualRankFusion().fuse(
        [dense], [sparse], 5
    )

    assert len(results) == 1
    assert results[0].rrf_score == pytest.approx(2 / 61)
    assert results[0].dense_hit == dense
    assert results[0].sparse_hit == sparse


def test_shared_parent_outranks_single_source(
    visual_asset_factory,
    visual_parent_factory,
):
    a, b, c = [
        visual_asset_factory(number=i)
        for i in range(1, 4)
    ]

    dense = [
        visual_parent_factory(a, rank=1),
        visual_parent_factory(b, rank=2),
    ]

    sparse = [
        visual_parent_factory(c, rank=1),
        visual_parent_factory(b, rank=2),
    ]

    results = VisualRankFusion().fuse(
        dense, sparse, 5
    )

    assert len(results) == 3
    assert results[0].asset == b
    assert results[0].rrf_score == pytest.approx(2 / 62)


def test_equal_scores_use_asset_id(
    visual_asset_factory,
    visual_parent_factory,
):
    a = visual_asset_factory(number=1)
    b = visual_asset_factory(number=2)

    results = VisualRankFusion().fuse(
        [visual_parent_factory(b)],
        [visual_parent_factory(a)],
        5,
    )

    assert [item.asset for item in results] == [a, b]


def test_top_k_and_contiguous_ranks(
    visual_asset_factory,
    visual_parent_factory,
):
    dense = [
        visual_parent_factory(
            visual_asset_factory(number=i),
            rank=i,
        )
        for i in range(1, 6)
    ]

    results = VisualRankFusion().fuse(
        dense, [], 3
    )

    assert len(results) == 3
    assert [item.fused_rank for item in results] == [
        1, 2, 3
    ]


@pytest.mark.parametrize("source", ["dense", "sparse"])
def test_duplicate_parent_rejected(
    source,
    visual_asset_factory,
    visual_parent_factory,
):
    asset = visual_asset_factory()

    hits = [
        visual_parent_factory(asset, rank=1),
        visual_parent_factory(asset, rank=2),
    ]

    dense = hits if source == "dense" else []
    sparse = hits if source == "sparse" else []

    with pytest.raises(
        ValueError,
        match="Duplicate parent",
    ):
        VisualRankFusion().fuse(dense, sparse, 5)


@pytest.mark.parametrize("source", ["dense", "sparse"])
def test_invalid_rank_sequence(
    source,
    visual_asset_factory,
    visual_parent_factory,
):
    hits = [
        visual_parent_factory(
            visual_asset_factory(),
            rank=2,
        )
    ]

    dense = hits if source == "dense" else []
    sparse = hits if source == "sparse" else []

    with pytest.raises(
        ValueError,
        match="Invalid parent ranking sequence",
    ):
        VisualRankFusion().fuse(dense, sparse, 5)


@pytest.mark.parametrize("k", [1, 10, 60, 100])
def test_custom_rrf_constant(
    k,
    visual_asset_factory,
    visual_parent_factory,
):
    parent = visual_parent_factory(
        visual_asset_factory()
    )

    result = VisualRankFusion(k=k).fuse(
        [parent], [parent], 1
    )[0]

    assert result.rrf_score == pytest.approx(
        2 / (k + 1)
    )


def test_raw_scores_do_not_control_fusion(
    visual_asset_factory,
    visual_parent_factory,
):
    a = visual_asset_factory(number=1)
    b = visual_asset_factory(number=2)

    dense = [
        visual_parent_factory(a, rank=1, score=0.9),
        visual_parent_factory(b, rank=2, score=0.8),
    ]

    sparse = [
        visual_parent_factory(b, rank=1, score=1000),
        visual_parent_factory(a, rank=2, score=1),
    ]

    results = VisualRankFusion().fuse(
        dense, sparse, 2
    )

    assert results[0].rrf_score == pytest.approx(
        results[1].rrf_score
    )

    assert results[0].asset == a


def test_inconsistent_shared_metadata_rejected(
    visual_asset_factory,
    visual_parent_factory,
):
    first = visual_asset_factory(
        number=1,
        caption="Original caption",
    )

    second = visual_asset_factory(
        number=1,
        caption="Different caption",
    )

    with pytest.raises(
        ValueError,
        match="Fused parent metadata mismatch",
    ):
        VisualRankFusion().fuse(
            [visual_parent_factory(first)],
            [visual_parent_factory(second)],
            5,
        )


def test_input_rankings_not_mutated(
    visual_asset_factory,
    visual_parent_factory,
):
    parent = visual_parent_factory(
        visual_asset_factory()
    )

    dense = [parent]
    sparse = [parent]

    original = parent.model_dump()

    VisualRankFusion().fuse(dense, sparse, 5)

    assert dense == [parent]
    assert sparse == [parent]
    assert parent.model_dump() == original
