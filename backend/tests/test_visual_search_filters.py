import pytest
from qdrant_client import QdrantClient, models

from app.models.visual import VisualType
from app.models.visual_retrieval import VisualSearchRequest
from app.multimodal.search_filters import build_visual_filter


def test_no_filters():
    request = VisualSearchRequest(query="architecture")

    assert build_visual_filter(request) is None


def test_document_filter():
    request = VisualSearchRequest(
        query="architecture",
        document_ids=["paper-b", "paper-a"],
    )

    result = build_visual_filter(request)

    assert len(result.must) == 1
    assert result.must[0].key == "document_id"
    assert result.must[0].match.any == [
        "paper-a", "paper-b"
    ]


def test_visual_type_filter():
    request = VisualSearchRequest(
        query="results",
        visual_types=[VisualType.TABLE],
    )

    result = build_visual_filter(request)

    assert len(result.must) == 1
    assert result.must[0].key == "visual_type"
    assert result.must[0].match.any == ["table"]


def test_combined_filters():
    request = VisualSearchRequest(
        query="results",
        document_ids=["paper-a"],
        visual_types=[VisualType.TABLE],
    )

    result = build_visual_filter(request)

    assert len(result.must) == 2

    assert {
        condition.key for condition in result.must
    } == {"document_id", "visual_type"}


def test_duplicate_documents_removed():
    request = VisualSearchRequest(
        query="results",
        document_ids=[
            "paper-b",
            "paper-a",
            "paper-b",
        ],
    )

    result = build_visual_filter(request)

    assert result.must[0].match.any == [
        "paper-a", "paper-b"
    ]


def test_duplicate_visual_types_removed():
    request = VisualSearchRequest(
        query="results",
        visual_types=[
            VisualType.TABLE,
            VisualType.FIGURE,
            VisualType.TABLE,
        ],
    )

    result = build_visual_filter(request)

    assert result.must[0].match.any == [
        "figure", "table"
    ]


@pytest.mark.parametrize("visual_type", list(VisualType))
def test_all_visual_types(visual_type):
    request = VisualSearchRequest(
        query="results",
        visual_types=[visual_type],
    )

    result = build_visual_filter(request)

    assert result.must[0].match.any == [
        visual_type.value
    ]


def test_request_not_mutated():
    request = VisualSearchRequest(
        query="results",
        document_ids=["b", "a", "b"],
        visual_types=[
            VisualType.TABLE,
            VisualType.FIGURE,
        ],
    )

    original = request.model_dump()

    build_visual_filter(request)

    assert request.model_dump() == original


def test_real_qdrant_filter_semantics():
    client = QdrantClient(":memory:")

    try:
        client.create_collection(
            collection_name="visual_filter_test",
            vectors_config=models.VectorParams(
                size=2,
                distance=models.Distance.COSINE,
            ),
        )

        records = [
            (1, "paper-a", "table"),
            (2, "paper-a", "figure"),
            (3, "paper-b", "table"),
            (4, "paper-c", "table"),
            (5, "paper-b", "figure"),
        ]

        client.upsert(
            collection_name="visual_filter_test",
            points=[
                models.PointStruct(
                    id=point_id,
                    vector=[1.0, 0.0],
                    payload={
                        "document_id": document_id,
                        "visual_type": visual_type,
                    },
                )
                for point_id, document_id, visual_type
                in records
            ],
        )

        request = VisualSearchRequest(
            query="experimental results",
            document_ids=["paper-a", "paper-b"],
            visual_types=[VisualType.TABLE],
        )

        points, _ = client.scroll(
            collection_name="visual_filter_test",
            scroll_filter=build_visual_filter(request),
            limit=10,
        )

        assert {point.id for point in points} == {1, 3}

    finally:
        client.close()
