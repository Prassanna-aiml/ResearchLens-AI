import pytest

from app.multimodal.parent_aggregation import (
    aggregate_visual_parents,
)


def test_empty_children():
    assert aggregate_visual_parents([]) == []


def test_single_child(visual_child_factory):
    child = visual_child_factory()

    results = aggregate_visual_parents([child])

    assert len(results) == 1
    assert results[0].asset == child.representation.asset
    assert results[0].best_child == child
    assert results[0].matched_children == [child]
    assert results[0].score == child.score
    assert results[0].rank == 1


def test_multiple_children_same_asset(
    visual_asset_factory,
    visual_child_factory,
):
    asset = visual_asset_factory()

    children = [
        visual_child_factory(
            asset=asset,
            point_id=f"point-{index}",
            score=score,
            rank=index + 1,
            segment_index=index,
        )
        for index, score in enumerate(
            [0.82, 0.94, 0.76]
        )
    ]

    results = aggregate_visual_parents(children)

    assert len(results) == 1
    assert results[0].score == 0.94
    assert results[0].best_child == children[1]
    assert results[0].matched_children == [
        children[1],
        children[0],
        children[2],
    ]


def test_multiple_unique_assets(
    visual_asset_factory,
    visual_child_factory,
):
    children = [
        visual_child_factory(
            asset=visual_asset_factory(number=index),
            point_id=f"point-{index}",
            score=score,
            rank=index,
        )
        for index, score in enumerate(
            [0.4, 0.9, 0.7],
            start=1,
        )
    ]

    results = aggregate_visual_parents(children)

    assert [item.score for item in results] == [
        0.9, 0.7, 0.4
    ]

    assert [item.rank for item in results] == [1, 2, 3]


def test_duplicate_point_rejected(visual_child_factory):
    child = visual_child_factory()

    with pytest.raises(
        ValueError,
        match="Duplicate visual child point",
    ):
        aggregate_visual_parents([child, child])


def test_child_score_tie_uses_rank(
    visual_child_factory,
):
    first = visual_child_factory(
        point_id="a",
        score=0.8,
        rank=2,
    )

    second = visual_child_factory(
        point_id="b",
        score=0.8,
        rank=1,
        segment_index=1,
    )

    result = aggregate_visual_parents(
        [first, second]
    )[0]

    assert result.best_child == second


def test_child_score_and_rank_tie_uses_point_id(
    visual_child_factory,
):
    first = visual_child_factory(
        point_id="z",
        score=0.8,
        rank=1,
    )

    second = visual_child_factory(
        point_id="a",
        score=0.8,
        rank=1,
        segment_index=1,
    )

    result = aggregate_visual_parents(
        [first, second]
    )[0]

    assert result.best_child == second


def test_parent_score_tie_uses_child_rank(
    visual_asset_factory,
    visual_child_factory,
):
    first = visual_child_factory(
        asset=visual_asset_factory(number=1),
        point_id="a",
        score=0.8,
        rank=2,
    )

    second = visual_child_factory(
        asset=visual_asset_factory(number=2),
        point_id="b",
        score=0.8,
        rank=1,
    )

    results = aggregate_visual_parents(
        [first, second]
    )

    assert results[0].best_child == second


def test_parent_complete_tie_uses_asset_id(
    visual_asset_factory,
    visual_child_factory,
):
    children = [
        visual_child_factory(
            asset=visual_asset_factory(number=number),
            point_id=f"point-{number}",
            score=0.8,
            rank=1,
        )
        for number in [3, 1, 2]
    ]

    results = aggregate_visual_parents(children)

    assert [item.asset.asset_id for item in results] == [
        f"{number:064x}" for number in [1, 2, 3]
    ]


def test_negative_scores_preserved(
    visual_child_factory,
):
    first = visual_child_factory(
        point_id="a",
        score=-0.9,
    )

    second = visual_child_factory(
        point_id="b",
        score=-0.2,
        segment_index=1,
    )

    result = aggregate_visual_parents(
        [first, second]
    )[0]

    assert result.score == -0.2


def test_input_order_independence(
    visual_asset_factory,
    visual_child_factory,
):
    children = [
        visual_child_factory(
            asset=visual_asset_factory(number=index),
            point_id=f"point-{index}",
            rank=index,
        )
        for index in range(1, 5)
    ]

    assert aggregate_visual_parents(
        children
    ) == aggregate_visual_parents(
        list(reversed(children))
    )


def test_input_not_mutated(visual_child_factory):
    child = visual_child_factory(rank=7)
    original = child.model_dump()

    aggregate_visual_parents([child])

    assert child.model_dump() == original
