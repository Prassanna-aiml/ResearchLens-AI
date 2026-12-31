from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.models.visual import VisualType
from app.multimodal.visual_reference_lookup import (
    VisualReferenceLookup,
)
from app.multimodal.visual_reference_parser import (
    parse_visual_references,
)


@pytest.fixture
def assets(visual_asset_factory):
    return [
        visual_asset_factory(
            number=1,
            label="Figure 1",
            page_number=3,
        ),
        visual_asset_factory(
            number=2,
            label="Figure 2",
            page_number=4,
        ),
        visual_asset_factory(
            number=3,
            label="Table 2",
            visual_type=VisualType.TABLE,
            page_number=8,
        ),
    ]


def record(asset):
    return SimpleNamespace(
        payload={
            "asset": asset.model_dump(mode="json")
        }
    )


@pytest.fixture
def store(assets):
    store = Mock()
    store.collection_name = "test_visuals"
    store.client.scroll.return_value = (
        [record(asset) for asset in assets],
        None,
    )
    return store


def lookup(store, query, document_ids, visual_types=None):
    return VisualReferenceLookup(store).lookup(
        references=parse_visual_references(query),
        document_ids=document_ids,
        visual_types=visual_types or [],
    )


def test_single_reference(store, assets):
    results = lookup(
        store,
        "Explain Figure 1",
        [assets[0].document_id],
    )

    assert results == [assets[0]]


def test_multiple_references(store, assets):
    results = lookup(
        store,
        "Compare Figures 1 and 2",
        [assets[0].document_id],
    )

    assert results == assets[:2]


def test_reference_order(store, assets):
    results = lookup(
        store,
        "Compare Figures 2 and 1",
        [assets[0].document_id],
    )

    assert results == [assets[1], assets[0]]


def test_mixed_visual_types(store, assets):
    results = lookup(
        store,
        "Compare Figure 1 and Table 2",
        [assets[0].document_id],
    )

    assert results == [assets[0], assets[2]]


def test_missing_reference(store, assets):
    assert lookup(
        store,
        "Explain Figure 99",
        [assets[0].document_id],
    ) == []


def test_no_explicit_references(store, assets):
    assert lookup(
        store,
        "Explain attention",
        [assets[0].document_id],
    ) == []

    store.client.scroll.assert_not_called()


def test_unscoped_reference(store):
    assert lookup(
        store,
        "Explain Figure 1",
        [],
    ) == []

    store.client.scroll.assert_not_called()


def test_excluded_reference_type(store, assets):
    assert lookup(
        store,
        "Explain Table 2",
        [assets[0].document_id],
        [VisualType.FIGURE],
    ) == []

    store.client.scroll.assert_not_called()


def test_duplicate_child_representations(store, assets):
    store.client.scroll.return_value = (
        [
            record(assets[0]),
            record(assets[0]),
            record(assets[1]),
        ],
        None,
    )

    assert lookup(
        store,
        "Compare Figures 1 and 2",
        [assets[0].document_id],
    ) == assets[:2]


def test_pagination(store, assets):
    store.client.scroll.side_effect = [
        ([record(assets[0])], "next-page"),
        ([record(assets[1])], None),
    ]

    assert lookup(
        store,
        "Compare Figures 1 and 2",
        [assets[0].document_id],
    ) == assets[:2]

    assert store.client.scroll.call_count == 2

    assert (
        store.client.scroll.call_args.kwargs["offset"]
        == "next-page"
    )


def test_document_scope_violation(store, assets):
    with pytest.raises(
        ValueError,
        match="escaped document scope",
    ):
        lookup(
            store,
            "Explain Figure 1",
            ["b" * 64],
        )


def test_type_scope_violation(store, assets):
    store.client.scroll.return_value = (
        [record(assets[2])],
        None,
    )

    with pytest.raises(
        ValueError,
        match="escaped type filter",
    ):
        lookup(
            store,
            "Explain Figure 1",
            [assets[0].document_id],
            [VisualType.FIGURE],
        )


def test_payload_only_lookup(store, assets):
    lookup(
        store,
        "Explain Figure 1",
        [assets[0].document_id],
    )

    kwargs = store.client.scroll.call_args.kwargs

    assert kwargs["with_vectors"] is False
    assert kwargs["with_payload"] == ["asset"]
    assert kwargs["collection_name"] == "test_visuals"
