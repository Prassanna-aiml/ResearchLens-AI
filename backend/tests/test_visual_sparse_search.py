from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient, models

from app.models.visual import VisualType
from app.models.visual_retrieval import VisualSearchRequest
from app.multimodal.visual_sparse_search import (
    VisualSparseSearchService,
)
from app.multimodal.visual_vector_store import VisualVectorStore

MODULE = "app.multimodal.visual_sparse_search"


@pytest.fixture
def vector_store():
    store = Mock()
    store.collection_name = "test_visuals"
    store.client.scroll.return_value = ([], None)
    return store


@pytest.fixture
def service(vector_store):
    return VisualSparseSearchService(
        vector_store=vector_store
    )


@pytest.fixture
def record_factory(
    visual_asset_factory,
    visual_child_factory,
):
    def create(
        point_id="point-1",
        number=1,
        text="Transformer architecture",
        asset=None,
        segment_index=0,
    ):
        if asset is None:
            asset = visual_asset_factory(number=number)

        child = visual_child_factory(
            asset=asset,
            point_id=str(point_id),
            segment_index=segment_index,
            text=text,
        )

        return SimpleNamespace(
            id=point_id,
            payload=child.representation.model_dump(
                mode="json"
            ),
        )

    return create


def test_injected_dependency(service, vector_store):
    assert service.vector_store is vector_store


def test_default_dependency():
    with patch(f"{MODULE}.VisualVectorStore") as store:
        service = VisualSparseSearchService()

    store.assert_called_once_with()
    assert service.vector_store is store.return_value


# -------------------------------------------------
# Corpus loading and pagination
# -------------------------------------------------


def test_empty_corpus(service, vector_store):
    request = VisualSearchRequest(query="attention")

    assert service.load_corpus(request) == []

    vector_store.ensure_collection.assert_called_once_with()

    vector_store.client.scroll.assert_called_once_with(
        collection_name="test_visuals",
        scroll_filter=None,
        limit=256,
        offset=None,
        with_payload=True,
        with_vectors=False,
    )


def test_multiple_scroll_pages(
    service,
    vector_store,
    record_factory,
):
    first = record_factory(
        point_id="point-3",
        number=3,
    )

    second = record_factory(
        point_id="point-1",
        number=1,
    )

    third = record_factory(
        point_id="point-2",
        number=2,
    )

    vector_store.client.scroll.side_effect = [
        ([first], "offset-1"),
        ([second], "offset-2"),
        ([third], None),
    ]

    corpus = service.load_corpus(
        VisualSearchRequest(query="attention")
    )

    assert [point_id for point_id, _ in corpus] == [
        "point-1",
        "point-2",
        "point-3",
    ]

    calls = vector_store.client.scroll.call_args_list

    assert len(calls) == 3

    assert [call.kwargs["offset"] for call in calls] == [
        None,
        "offset-1",
        "offset-2",
    ]

    for call in calls:
        assert call.kwargs["limit"] == 256
        assert call.kwargs["with_payload"] is True
        assert call.kwargs["with_vectors"] is False


def test_empty_intermediate_scroll_page(
    service,
    vector_store,
    record_factory,
):
    record = record_factory()

    vector_store.client.scroll.side_effect = [
        ([], "next-page"),
        ([record], None),
    ]

    corpus = service.load_corpus(
        VisualSearchRequest(query="attention")
    )

    assert len(corpus) == 1
    assert vector_store.client.scroll.call_count == 2


def test_duplicate_points_across_pages(
    service,
    vector_store,
    record_factory,
):
    record = record_factory()

    vector_store.client.scroll.side_effect = [
        ([record], "next-page"),
        ([record], None),
    ]

    corpus = service.load_corpus(
        VisualSearchRequest(query="attention")
    )

    assert len(corpus) == 1
    assert corpus[0][0] == "point-1"


def test_duplicate_point_latest_payload_retained(
    service,
    vector_store,
    record_factory,
):
    first = record_factory(
        text="Original transformer caption"
    )

    second = record_factory(
        text="Updated transformer caption"
    )

    vector_store.client.scroll.side_effect = [
        ([first], "next-page"),
        ([second], None),
    ]

    corpus = service.load_corpus(
        VisualSearchRequest(query="transformer")
    )

    assert len(corpus) == 1
    assert corpus[0][1].text == (
        "Updated transformer caption"
    )


def test_numeric_point_id_normalized(
    service,
    vector_store,
    record_factory,
):
    vector_store.client.scroll.return_value = (
        [record_factory(point_id=123)],
        None,
    )

    corpus = service.load_corpus(
        VisualSearchRequest(query="transformer")
    )

    assert corpus[0][0] == "123"


def test_document_filter_forwarded(
    service,
    vector_store,
):
    service.load_corpus(
        VisualSearchRequest(
            query="attention",
            document_ids=["document-a"],
        )
    )

    kwargs = vector_store.client.scroll.call_args.kwargs
    conditions = kwargs["scroll_filter"].must

    assert len(conditions) == 1
    assert conditions[0].key == "document_id"
    assert conditions[0].match.any == ["document-a"]


def test_visual_type_filter_forwarded(
    service,
    vector_store,
):
    service.load_corpus(
        VisualSearchRequest(
            query="accuracy",
            visual_types=[VisualType.TABLE],
        )
    )

    kwargs = vector_store.client.scroll.call_args.kwargs
    conditions = kwargs["scroll_filter"].must

    assert len(conditions) == 1
    assert conditions[0].key == "visual_type"
    assert conditions[0].match.any == ["table"]


def test_combined_filters_forwarded(
    service,
    vector_store,
):
    service.load_corpus(
        VisualSearchRequest(
            query="accuracy",
            document_ids=["document-a"],
            visual_types=[VisualType.TABLE],
        )
    )

    kwargs = vector_store.client.scroll.call_args.kwargs
    conditions = kwargs["scroll_filter"].must

    assert {item.key for item in conditions} == {
        "document_id",
        "visual_type",
    }


def test_filters_preserved_across_pages(
    service,
    vector_store,
    record_factory,
):
    vector_store.client.scroll.side_effect = [
        ([record_factory()], "next-page"),
        ([], None),
    ]

    service.load_corpus(
        VisualSearchRequest(
            query="transformer",
            document_ids=["document-a"],
            visual_types=[VisualType.FIGURE],
        )
    )

    first, second = (
        vector_store.client.scroll.call_args_list
    )

    assert first.kwargs["scroll_filter"] == (
        second.kwargs["scroll_filter"]
    )


# -------------------------------------------------
# Empty and unrelated queries
# -------------------------------------------------


@pytest.mark.parametrize(
    "query",
    ["!!!", "---", "...", "___", "?!?"],
)
def test_query_without_tokens_skips_database(
    service,
    vector_store,
    query,
):
    response = service.search(
        VisualSearchRequest(query=query)
    )

    assert response.total_results == 0
    assert response.total_child_hits == 0
    assert response.total_parent_candidates == 0
    assert response.results == []

    vector_store.ensure_collection.assert_not_called()
    vector_store.client.scroll.assert_not_called()


def test_empty_search_response(service):
    response = service.search(
        VisualSearchRequest(query="attention")
    )

    assert response.query == "attention"
    assert response.retrieval_method == "visual_bm25"
    assert response.total_child_hits == 0
    assert response.total_parent_candidates == 0
    assert response.total_results == 0
    assert response.results == []
    assert response.retrieval_time_ms >= 0


def test_corpus_without_lexical_tokens(
    service,
    vector_store,
    record_factory,
):
    vector_store.client.scroll.return_value = (
        [
            record_factory(text="!!!"),
            record_factory(
                point_id="point-2",
                number=2,
                text="---",
            ),
        ],
        None,
    )

    response = service.search(
        VisualSearchRequest(query="attention")
    )

    assert response.total_results == 0
    assert response.results == []


def test_mixed_empty_and_nonempty_tokens(
    service,
    vector_store,
    record_factory,
):
    vector_store.client.scroll.return_value = (
        [
            record_factory(text="!!!"),
            record_factory(
                point_id="point-2",
                number=2,
                text="Transformer architecture",
            ),
        ],
        None,
    )

    response = service.search(
        VisualSearchRequest(query="transformer")
    )

    assert response.total_results == 1
    assert response.results[0].best_child.point_id == (
        "point-2"
    )


def test_unrelated_query(
    service,
    vector_store,
    record_factory,
):
    vector_store.client.scroll.return_value = (
        [record_factory(text="Transformer architecture")],
        None,
    )

    response = service.search(
        VisualSearchRequest(query="cardiology")
    )

    assert response.total_results == 0


# -------------------------------------------------
# Token normalization
# -------------------------------------------------


@pytest.mark.parametrize(
    "text,query",
    [
        ("Transformer architecture", "TRANSFORMER"),
        ("BLEU-score accuracy", "bleu"),
        ("multi_head attention", "head"),
        ("ＢＬＥＵ translation", "BLEU"),
        ("Straße architecture", "STRASSE"),
        ("café evaluation", "cafe\u0301"),
        ("注意力 mechanism", "注意力"),
    ],
)
def test_normalized_lexical_matching(
    service,
    vector_store,
    record_factory,
    text,
    query,
):
    vector_store.client.scroll.return_value = (
        [record_factory(text=text)],
        None,
    )

    response = service.search(
        VisualSearchRequest(query=query)
    )

    assert response.total_results == 1
    assert response.results[0].best_child.representation.text == text


def test_no_substring_matching(
    service,
    vector_store,
    record_factory,
):
    vector_store.client.scroll.return_value = (
        [record_factory(text="Transformer architecture")],
        None,
    )

    response = service.search(
        VisualSearchRequest(query="transform")
    )

    assert response.total_results == 0


# -------------------------------------------------
# Actual BM25 scoring
# -------------------------------------------------


def test_positive_bm25_score(
    service,
    vector_store,
    record_factory,
):
    records = [
        record_factory(text="BLEU"),
        record_factory(
            point_id="point-2",
            number=2,
            text="accuracy",
        ),
        record_factory(
            point_id="point-3",
            number=3,
            text="latency",
        ),
    ]

    vector_store.client.scroll.return_value = (
        records,
        None,
    )

    response = service.search(
        VisualSearchRequest(query="BLEU")
    )

    assert response.total_results == 1
    assert response.results[0].score > 0


def test_zero_bm25_score_is_retained(
    service,
    vector_store,
    record_factory,
):
    vector_store.client.scroll.return_value = (
        [
            record_factory(text="BLEU"),
            record_factory(
                point_id="point-2",
                number=2,
                text="latency",
            ),
        ],
        None,
    )

    response = service.search(
        VisualSearchRequest(query="BLEU")
    )

    assert response.total_results == 1
    assert response.results[0].score == pytest.approx(0.0)


def test_negative_bm25_score_is_retained(
    service,
    vector_store,
    record_factory,
):
    vector_store.client.scroll.return_value = (
        [record_factory(text="Transformer")],
        None,
    )

    response = service.search(
        VisualSearchRequest(query="Transformer")
    )

    assert response.total_results == 1
    assert response.results[0].score < 0


def test_nonmatching_zero_score_excluded(
    service,
    vector_store,
    record_factory,
):
    vector_store.client.scroll.return_value = (
        [
            record_factory(text="BLEU"),
            record_factory(
                point_id="point-2",
                number=2,
                text="latency",
            ),
        ],
        None,
    )

    response = service.search(
        VisualSearchRequest(query="BLEU")
    )

    assert response.total_results == 1
    assert response.results[0].best_child.point_id == (
        "point-1"
    )


def test_bm25_score_threshold_not_applied(
    service,
    vector_store,
    record_factory,
):
    vector_store.client.scroll.return_value = (
        [record_factory(text="Transformer")],
        None,
    )

    response = service.search(
        VisualSearchRequest(
            query="Transformer",
            score_threshold=1.0,
        )
    )

    assert response.total_results == 1
    assert response.results[0].score < 0


def test_term_frequency_ranking(
    service,
    vector_store,
    record_factory,
):
    texts = [
        "bleu bleu bleu",
        "bleu model result",
        "latency inference speed",
        "memory training cost",
        "encoder decoder layers",
    ]

    records = [
        record_factory(
            point_id=f"point-{number}",
            number=number,
            text=text,
        )
        for number, text in enumerate(texts, start=1)
    ]

    vector_store.client.scroll.return_value = (
        records,
        None,
    )

    response = service.search(
        VisualSearchRequest(query="bleu")
    )

    assert response.total_results == 2

    assert response.results[0].best_child.point_id == (
        "point-1"
    )

    assert response.results[0].score > (
        response.results[1].score
    )


def test_deterministic_score_tie(
    service,
    vector_store,
    record_factory,
):
    vector_store.client.scroll.return_value = (
        [
            record_factory(
                point_id="point-z",
                number=1,
                text="Transformer",
            ),
            record_factory(
                point_id="point-a",
                number=2,
                text="Transformer",
            ),
        ],
        None,
    )

    response = service.search(
        VisualSearchRequest(query="transformer")
    )

    assert [
        result.best_child.point_id
        for result in response.results
    ] == ["point-a", "point-z"]

    assert response.results[0].score == pytest.approx(
        response.results[1].score
    )


# -------------------------------------------------
# Parent aggregation and result limits
# -------------------------------------------------


def test_multiple_children_same_parent(
    service,
    vector_store,
    record_factory,
    visual_asset_factory,
):
    asset = visual_asset_factory()

    vector_store.client.scroll.return_value = (
        [
            record_factory(
                asset=asset,
                point_id="point-1",
                segment_index=0,
                text="Transformer encoder",
            ),
            record_factory(
                asset=asset,
                point_id="point-2",
                segment_index=1,
                text="Transformer decoder",
            ),
        ],
        None,
    )

    response = service.search(
        VisualSearchRequest(query="transformer")
    )

    assert response.total_child_hits == 2
    assert response.total_parent_candidates == 1
    assert response.total_results == 1

    parent = response.results[0]

    assert parent.asset == asset
    assert len(parent.matched_children) == 2

    assert parent.score == max(
        child.score
        for child in parent.matched_children
    )


def test_candidate_limit(
    service,
    vector_store,
    record_factory,
):
    records = [
        record_factory(
            point_id=f"point-{number}",
            number=number,
            text="Transformer",
        )
        for number in range(1, 6)
    ]

    vector_store.client.scroll.return_value = (
        records,
        None,
    )

    response = service.search(
        VisualSearchRequest(
            query="transformer",
            top_k=2,
            candidate_top_k=3,
        )
    )

    assert response.total_child_hits == 3
    assert response.total_parent_candidates == 3
    assert response.total_results == 2

    assert [
        result.rank for result in response.results
    ] == [1, 2]


def test_candidate_crowding(
    service,
    vector_store,
    record_factory,
    visual_asset_factory,
):
    asset = visual_asset_factory()

    vector_store.client.scroll.return_value = (
        [
            record_factory(
                asset=asset,
                point_id="point-1",
                segment_index=0,
                text="Transformer",
            ),
            record_factory(
                asset=asset,
                point_id="point-2",
                segment_index=1,
                text="Transformer",
            ),
            record_factory(
                number=2,
                point_id="point-3",
                text="Transformer",
            ),
        ],
        None,
    )

    response = service.search(
        VisualSearchRequest(
            query="transformer",
            top_k=2,
            candidate_top_k=2,
        )
    )

    assert response.total_child_hits == 2
    assert response.total_parent_candidates == 1
    assert response.total_results == 1


def test_original_asset_metadata_preserved(
    service,
    vector_store,
    record_factory,
    visual_asset_factory,
):
    asset = visual_asset_factory(
        filename="attention.pdf",
        page_number=8,
        caption="BLEU translation accuracy",
        visual_type=VisualType.TABLE,
    )

    vector_store.client.scroll.return_value = (
        [
            record_factory(
                asset=asset,
                text="BLEU translation accuracy",
            )
        ],
        None,
    )

    response = service.search(
        VisualSearchRequest(query="BLEU")
    )

    assert response.results[0].asset == asset


def test_request_not_mutated(service):
    request = VisualSearchRequest(
        query="Transformer",
        document_ids=["document-a"],
        visual_types=[VisualType.FIGURE],
    )

    original = request.model_dump()

    service.search(request)

    assert request.model_dump() == original


# -------------------------------------------------
# Failure propagation
# -------------------------------------------------


def test_collection_failure(
    service,
    vector_store,
):
    vector_store.ensure_collection.side_effect = (
        RuntimeError("Collection unavailable")
    )

    with pytest.raises(
        RuntimeError,
        match="Collection unavailable",
    ):
        service.search(
            VisualSearchRequest(query="transformer")
        )

    vector_store.client.scroll.assert_not_called()


def test_scroll_failure(
    service,
    vector_store,
):
    vector_store.client.scroll.side_effect = RuntimeError(
        "Scroll unavailable"
    )

    with pytest.raises(
        RuntimeError,
        match="Scroll unavailable",
    ):
        service.search(
            VisualSearchRequest(query="transformer")
        )


def test_later_page_failure(
    service,
    vector_store,
    record_factory,
):
    vector_store.client.scroll.side_effect = [
        ([record_factory()], "next-page"),
        RuntimeError("Second page unavailable"),
    ]

    with pytest.raises(
        RuntimeError,
        match="Second page unavailable",
    ):
        service.search(
            VisualSearchRequest(query="transformer")
        )


@pytest.mark.parametrize("payload", [{}, None])
def test_invalid_payload(
    service,
    vector_store,
    payload,
):
    vector_store.client.scroll.return_value = (
        [
            SimpleNamespace(
                id="invalid-point",
                payload=payload,
            )
        ],
        None,
    )

    with pytest.raises(ValidationError):
        service.search(
            VisualSearchRequest(query="transformer")
        )


# -------------------------------------------------
# Real in-memory Qdrant integration
# -------------------------------------------------


@pytest.fixture
def local_store():
    client = QdrantClient(":memory:")

    store = VisualVectorStore(
        client=client,
        collection_name="test_visual_sparse",
    )

    store.ensure_collection()

    try:
        yield store
    finally:
        client.close()


@pytest.fixture
def local_service(local_store):
    return VisualSparseSearchService(
        vector_store=local_store
    )


@pytest.fixture
def indexed_corpus(
    local_store,
    visual_asset_factory,
    visual_child_factory,
):
    document_a = "d" * 64
    document_b = "e" * 64

    figure = visual_asset_factory(
        number=1,
        document_id=document_a,
        visual_type=VisualType.FIGURE,
    )

    table = visual_asset_factory(
        number=2,
        document_id=document_a,
        visual_type=VisualType.TABLE,
    )

    other_figure = visual_asset_factory(
        number=3,
        document_id=document_b,
        visual_type=VisualType.FIGURE,
    )

    entries = [
        (figure, 0, "Transformer encoder attention"),
        (figure, 1, "Transformer decoder attention"),
        (table, 0, "BLEU translation accuracy"),
        (other_figure, 0, "Transformer training loss"),
    ]

    points = []

    for asset, segment, text in entries:
        representation = visual_child_factory(
            asset=asset,
            segment_index=segment,
            text=text,
        ).representation

        payload = representation.model_dump(mode="json")

        payload.update({
            "document_id": asset.document_id,
            "visual_type": asset.visual_type.value,
            "asset_id": asset.asset_id,
        })

        points.append(
            models.PointStruct(
                id=local_store.generate_point_id(
                    representation.representation_id
                ),
                vector=[1.0] + [0.0] * 383,
                payload=payload,
            )
        )

    local_store.client.upsert(
        collection_name=local_store.collection_name,
        points=points,
        wait=True,
    )

    return {
        "figure": figure,
        "table": table,
        "other_figure": other_figure,
        "document_a": document_a,
        "document_b": document_b,
    }


def test_real_qdrant_empty_collection(local_service):
    response = local_service.search(
        VisualSearchRequest(query="transformer")
    )

    assert response.total_results == 0


def test_real_qdrant_exact_keyword(
    local_service,
    indexed_corpus,
):
    response = local_service.search(
        VisualSearchRequest(query="BLEU")
    )

    assert response.total_results == 1
    assert response.results[0].asset == (
        indexed_corpus["table"]
    )


def test_real_qdrant_parent_aggregation(
    local_service,
    indexed_corpus,
):
    response = local_service.search(
        VisualSearchRequest(query="attention")
    )

    assert response.total_child_hits == 2
    assert response.total_parent_candidates == 1
    assert response.total_results == 1

    assert response.results[0].asset == (
        indexed_corpus["figure"]
    )


def test_real_qdrant_document_isolation(
    local_service,
    indexed_corpus,
):
    response = local_service.search(
        VisualSearchRequest(
            query="transformer",
            document_ids=[indexed_corpus["document_b"]],
        )
    )

    assert response.total_results == 1
    assert response.results[0].asset == (
        indexed_corpus["other_figure"]
    )


def test_real_qdrant_visual_type_filter(
    local_service,
    indexed_corpus,
):
    response = local_service.search(
        VisualSearchRequest(
            query="transformer BLEU",
            visual_types=[VisualType.TABLE],
        )
    )

    assert response.total_results == 1
    assert response.results[0].asset == (
        indexed_corpus["table"]
    )


def test_real_qdrant_combined_filters(
    local_service,
    indexed_corpus,
):
    response = local_service.search(
        VisualSearchRequest(
            query="transformer BLEU",
            document_ids=[indexed_corpus["document_a"]],
            visual_types=[VisualType.FIGURE],
        )
    )

    assert response.total_child_hits == 2
    assert response.total_results == 1
    assert response.results[0].asset == (
        indexed_corpus["figure"]
    )


def test_real_qdrant_unknown_document(
    local_service,
    indexed_corpus,
):
    response = local_service.search(
        VisualSearchRequest(
            query="transformer",
            document_ids=["unknown-document"],
        )
    )

    assert response.total_results == 0


def test_real_qdrant_unrelated_query(
    local_service,
    indexed_corpus,
):
    response = local_service.search(
        VisualSearchRequest(query="cardiology")
    )

    assert response.total_results == 0


def test_real_qdrant_repeated_search(
    local_service,
    indexed_corpus,
):
    request = VisualSearchRequest(
        query="transformer BLEU"
    )

    first = local_service.search(request)
    second = local_service.search(request)

    assert first.results == second.results
    assert first.total_child_hits == second.total_child_hits
    assert first.total_results == second.total_results

