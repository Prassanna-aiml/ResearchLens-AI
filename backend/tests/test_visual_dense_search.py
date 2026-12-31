from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient, models

from app.models.visual import VisualType
from app.models.visual_retrieval import VisualSearchRequest
from app.multimodal.visual_dense_search import (
    VisualDenseSearchService,
)
from app.multimodal.visual_vector_store import (
    VisualVectorStore,
)

MODULE = "app.multimodal.visual_dense_search"


@pytest.fixture
def embedding_service():
    service = Mock()
    service.embed_query.return_value = [1.0] + [0.0] * 383
    return service


@pytest.fixture
def vector_store():
    store = Mock()
    store.collection_name = "test_visuals"

    store.client.query_points.return_value = (
        SimpleNamespace(points=[])
    )

    return store


@pytest.fixture
def service(embedding_service, vector_store):
    return VisualDenseSearchService(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )


@pytest.fixture
def point_factory(visual_child_factory):
    def create(
        asset=None,
        point_id="point-1",
        score=0.9,
        segment_index=0,
        text="Transformer architecture",
    ):
        child = visual_child_factory(
            asset=asset,
            point_id=point_id,
            score=score,
            segment_index=segment_index,
            text=text,
        )

        return SimpleNamespace(
            id=point_id,
            score=score,
            payload=child.representation.model_dump(
                mode="json"
            ),
        )

    return create


def test_injected_dependencies(
    service,
    embedding_service,
    vector_store,
):
    assert service.embedding_service is embedding_service
    assert service.vector_store is vector_store


def test_default_dependencies():
    with (
        patch(f"{MODULE}.EmbeddingService") as embedding,
        patch(f"{MODULE}.VisualVectorStore") as store,
    ):
        service = VisualDenseSearchService()

    embedding.assert_called_once_with()
    store.assert_called_once_with()

    assert service.embedding_service is embedding.return_value
    assert service.vector_store is store.return_value


def test_empty_search_response(service):
    result = service.search(
        VisualSearchRequest(query="attention")
    )

    assert result.query == "attention"
    assert result.retrieval_method == "visual_dense"
    assert result.total_child_hits == 0
    assert result.total_parent_candidates == 0
    assert result.total_results == 0
    assert result.results == []
    assert result.retrieval_time_ms >= 0


def test_query_embedding(
    service,
    embedding_service,
):
    service.search(
        VisualSearchRequest(
            query="Transformer attention"
        )
    )

    embedding_service.embed_query.assert_called_once_with(
        "Transformer attention"
    )


def test_collection_initialization(
    service,
    vector_store,
):
    service.search(
        VisualSearchRequest(query="attention")
    )

    vector_store.ensure_collection.assert_called_once_with()


def test_qdrant_query_parameters(
    service,
    embedding_service,
    vector_store,
):
    request = VisualSearchRequest(
        query="attention",
        top_k=3,
        candidate_top_k=12,
        score_threshold=0.65,
    )

    service.search(request)

    vector_store.client.query_points.assert_called_once_with(
        collection_name="test_visuals",
        query=embedding_service.embed_query.return_value,
        query_filter=None,
        limit=12,
        score_threshold=0.65,
        with_payload=True,
        with_vectors=False,
    )


def test_document_filter_forwarded(
    service,
    vector_store,
):
    service.search(
        VisualSearchRequest(
            query="attention",
            document_ids=["document-a"],
        )
    )

    kwargs = vector_store.client.query_points.call_args.kwargs
    conditions = kwargs["query_filter"].must

    assert len(conditions) == 1
    assert conditions[0].key == "document_id"
    assert conditions[0].match.any == ["document-a"]


def test_visual_type_filter_forwarded(
    service,
    vector_store,
):
    service.search(
        VisualSearchRequest(
            query="accuracy",
            visual_types=[VisualType.TABLE],
        )
    )

    kwargs = vector_store.client.query_points.call_args.kwargs
    conditions = kwargs["query_filter"].must

    assert len(conditions) == 1
    assert conditions[0].key == "visual_type"
    assert conditions[0].match.any == ["table"]


def test_combined_filters_forwarded(
    service,
    vector_store,
):
    service.search(
        VisualSearchRequest(
            query="accuracy",
            document_ids=["document-a"],
            visual_types=[VisualType.TABLE],
        )
    )

    kwargs = vector_store.client.query_points.call_args.kwargs
    conditions = kwargs["query_filter"].must

    assert len(conditions) == 2

    assert {item.key for item in conditions} == {
        "document_id",
        "visual_type",
    }


def test_single_visual_result(
    service,
    vector_store,
    point_factory,
    visual_asset_factory,
):
    asset = visual_asset_factory()

    vector_store.client.query_points.return_value.points = [
        point_factory(asset=asset, score=0.95)
    ]

    result = service.search(
        VisualSearchRequest(query="attention")
    )

    assert result.total_child_hits == 1
    assert result.total_parent_candidates == 1
    assert result.total_results == 1

    hit = result.results[0]

    assert hit.asset == asset
    assert hit.score == pytest.approx(0.95)
    assert hit.rank == 1
    assert hit.best_child.point_id == "point-1"
    assert hit.best_child.rank == 1


def test_multiple_children_same_parent(
    service,
    vector_store,
    point_factory,
    visual_asset_factory,
):
    asset = visual_asset_factory()

    vector_store.client.query_points.return_value.points = [
        point_factory(
            asset=asset,
            point_id="point-1",
            score=0.95,
            segment_index=0,
        ),
        point_factory(
            asset=asset,
            point_id="point-2",
            score=0.85,
            segment_index=1,
        ),
    ]

    result = service.search(
        VisualSearchRequest(query="attention")
    )

    assert result.total_child_hits == 2
    assert result.total_parent_candidates == 1
    assert result.total_results == 1

    parent = result.results[0]

    assert len(parent.matched_children) == 2
    assert parent.best_child.point_id == "point-1"
    assert parent.score == pytest.approx(0.95)


def test_parent_ranking_and_top_k(
    service,
    vector_store,
    point_factory,
    visual_asset_factory,
):
    assets = [
        visual_asset_factory(number=number)
        for number in range(1, 4)
    ]

    vector_store.client.query_points.return_value.points = [
        point_factory(
            asset=assets[0],
            point_id="point-1",
            score=0.95,
        ),
        point_factory(
            asset=assets[1],
            point_id="point-2",
            score=0.85,
        ),
        point_factory(
            asset=assets[2],
            point_id="point-3",
            score=0.75,
        ),
    ]

    result = service.search(
        VisualSearchRequest(
            query="attention",
            top_k=2,
        )
    )

    assert result.total_child_hits == 3
    assert result.total_parent_candidates == 3
    assert result.total_results == 2

    assert [hit.asset for hit in result.results] == assets[:2]
    assert [hit.rank for hit in result.results] == [1, 2]


def test_original_metadata_preserved(
    service,
    vector_store,
    point_factory,
    visual_asset_factory,
):
    asset = visual_asset_factory(
        page_number=7,
        filename="transformer.pdf",
        caption="Multi-head attention architecture",
    )

    vector_store.client.query_points.return_value.points = [
        point_factory(asset=asset)
    ]

    result = service.search(
        VisualSearchRequest(query="attention")
    )

    assert result.results[0].asset.model_dump() == (
        asset.model_dump()
    )


def test_invalid_payload_rejected(
    service,
    vector_store,
):
    vector_store.client.query_points.return_value.points = [
        SimpleNamespace(
            id="invalid-point",
            score=0.9,
            payload={},
        )
    ]

    with pytest.raises(ValidationError):
        service.search(
            VisualSearchRequest(query="attention")
        )


def test_duplicate_points_rejected(
    service,
    vector_store,
    point_factory,
):
    point = point_factory()

    vector_store.client.query_points.return_value.points = [
        point,
        point,
    ]

    with pytest.raises(
        ValueError,
        match="Duplicate visual child point",
    ):
        service.search(
            VisualSearchRequest(query="attention")
        )


def test_collection_failure_propagated(
    service,
    vector_store,
    embedding_service,
):
    vector_store.ensure_collection.side_effect = RuntimeError(
        "Collection unavailable"
    )

    with pytest.raises(
        RuntimeError,
        match="Collection unavailable",
    ):
        service.search(
            VisualSearchRequest(query="attention")
        )

    embedding_service.embed_query.assert_not_called()
    vector_store.client.query_points.assert_not_called()


def test_embedding_failure_propagated(
    service,
    vector_store,
    embedding_service,
):
    embedding_service.embed_query.side_effect = RuntimeError(
        "Embedding failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Embedding failed",
    ):
        service.search(
            VisualSearchRequest(query="attention")
        )

    vector_store.client.query_points.assert_not_called()


def test_qdrant_failure_propagated(
    service,
    vector_store,
):
    vector_store.client.query_points.side_effect = RuntimeError(
        "Search unavailable"
    )

    with pytest.raises(
        RuntimeError,
        match="Search unavailable",
    ):
        service.search(
            VisualSearchRequest(query="attention")
        )


def test_request_not_mutated(service):
    request = VisualSearchRequest(
        query="attention",
        document_ids=["document-a"],
        visual_types=[VisualType.FIGURE],
    )

    original = request.model_dump()

    service.search(request)

    assert request.model_dump() == original


@pytest.fixture
def local_store():
    client = QdrantClient(":memory:")

    store = VisualVectorStore(
        client=client,
        collection_name="test_visual_dense",
    )

    store.ensure_collection()

    try:
        yield store
    finally:
        client.close()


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
        (figure, 0, [1.0, 0.0]),
        (figure, 1, [0.9, 0.1]),
        (table, 0, [0.8, 0.6]),
        (other_figure, 0, [0.0, 1.0]),
    ]

    points = []

    for asset, segment, coordinates in entries:
        child = visual_child_factory(
            asset=asset,
            segment_index=segment,
        )

        representation = child.representation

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
                vector=coordinates + [0.0] * 382,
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


@pytest.fixture
def local_service(local_store, embedding_service):
    return VisualDenseSearchService(
        embedding_service=embedding_service,
        vector_store=local_store,
    )


def test_real_qdrant_empty_collection(local_service):
    result = local_service.search(
        VisualSearchRequest(query="attention")
    )

    assert result.total_results == 0
    assert result.results == []


def test_real_qdrant_similarity_ranking(
    local_service,
    indexed_corpus,
):
    result = local_service.search(
        VisualSearchRequest(
            query="attention",
            score_threshold=0.1,
        )
    )

    assert result.total_child_hits == 3
    assert result.total_parent_candidates == 2

    assert result.results[0].asset == indexed_corpus["figure"]
    assert result.results[1].asset == indexed_corpus["table"]

    assert result.results[0].score == pytest.approx(1.0)
    assert result.results[1].score == pytest.approx(
        0.8,
        abs=1e-6,
    )


def test_real_qdrant_document_isolation(
    local_service,
    indexed_corpus,
):
    result = local_service.search(
        VisualSearchRequest(
            query="attention",
            document_ids=[indexed_corpus["document_b"]],
            score_threshold=-1.0,
        )
    )

    assert result.total_results == 1
    assert result.results[0].asset == (
        indexed_corpus["other_figure"]
    )


def test_real_qdrant_visual_type_filter(
    local_service,
    indexed_corpus,
):
    result = local_service.search(
        VisualSearchRequest(
            query="accuracy",
            visual_types=[VisualType.TABLE],
            score_threshold=-1.0,
        )
    )

    assert result.total_results == 1
    assert result.results[0].asset == indexed_corpus["table"]


def test_real_qdrant_combined_filters(
    local_service,
    indexed_corpus,
):
    result = local_service.search(
        VisualSearchRequest(
            query="architecture",
            document_ids=[indexed_corpus["document_a"]],
            visual_types=[VisualType.FIGURE],
            score_threshold=-1.0,
        )
    )

    assert result.total_child_hits == 2
    assert result.total_results == 1
    assert result.results[0].asset == indexed_corpus["figure"]


def test_real_qdrant_score_threshold(
    local_service,
    indexed_corpus,
):
    result = local_service.search(
        VisualSearchRequest(
            query="attention",
            score_threshold=0.95,
        )
    )

    assert result.total_child_hits == 2
    assert result.total_results == 1
    assert result.results[0].asset == indexed_corpus["figure"]


def test_real_qdrant_candidate_limit(
    local_service,
    indexed_corpus,
):
    result = local_service.search(
        VisualSearchRequest(
            query="attention",
            top_k=2,
            candidate_top_k=2,
            score_threshold=-1.0,
        )
    )

    assert result.total_child_hits == 2
    assert result.total_parent_candidates == 1
    assert result.total_results == 1
    assert result.results[0].asset == indexed_corpus["figure"]


def test_real_qdrant_unknown_document(
    local_service,
    indexed_corpus,
):
    result = local_service.search(
        VisualSearchRequest(
            query="attention",
            document_ids=["unknown-document"],
        )
    )

    assert result.total_results == 0


def test_real_qdrant_repeated_search(
    local_service,
    indexed_corpus,
):
    request = VisualSearchRequest(
        query="attention",
        score_threshold=0.1,
    )

    first = local_service.search(request)
    second = local_service.search(request)

    assert first.results == second.results
    assert first.total_child_hits == second.total_child_hits
    assert first.total_results == second.total_results

