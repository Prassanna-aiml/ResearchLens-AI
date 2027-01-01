from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from qdrant_client import QdrantClient, models

from app.comparison.document_resolver import (
    DocumentIdentityResolver,
    DocumentMetadataError,
    DocumentNotFoundError,
    InvalidDocumentSelectionError,
)
from app.retrieval.vector_store import VectorStore

PAPER_A = "a" * 64
PAPER_B = "b" * 64
PAPER_C = "c" * 64


@pytest.fixture
def vector_store():
    client = QdrantClient(":memory:")

    store = VectorStore(
        client=client,
        collection_name="test_comparison_documents",
    )

    store.ensure_collection()

    yield store

    client.close()


def insert_document(
    store,
    document_id,
    filename,
    count,
):
    points = []

    for index in range(count):
        points.append(
            models.PointStruct(
                id=store.generate_point_id(f"{document_id}-{index}"),
                vector=[1.0] + [0.0] * (store.dimension - 1),
                payload={
                    "document_id": document_id,
                    "filename": filename,
                    "chunk_id": f"{document_id}-{index}",
                    "text": f"Research evidence {index}",
                },
            )
        )

    store.client.upsert(
        collection_name=store.collection_name,
        points=points,
        wait=True,
    )


@pytest.fixture
def populated_store(vector_store):
    insert_document(
        vector_store,
        PAPER_A,
        "transformer.pdf",
        3,
    )

    insert_document(
        vector_store,
        PAPER_B,
        "tensor-product-attention.pdf",
        5,
    )

    return vector_store


def make_record(
    point_id=1,
    document_id=PAPER_A,
    filename="paper.pdf",
):
    return SimpleNamespace(
        id=point_id,
        payload={
            "document_id": document_id,
            "filename": filename,
        },
    )


def make_mock_store(count=1):
    store = Mock(spec=VectorStore)
    store.collection_name = "test_collection"
    store.client = Mock()
    store.count_document_points.return_value = count

    store.client.scroll.return_value = (
        [make_record()],
        None,
    )

    return store


def test_resolve_single_document(populated_store):
    resolver = DocumentIdentityResolver(populated_store)

    paper = resolver.resolve_document(PAPER_A)

    assert paper.document_id == PAPER_A
    assert paper.filename == "transformer.pdf"
    assert paper.indexed_chunks == 3


def test_resolve_multiple_documents(populated_store):
    resolver = DocumentIdentityResolver(populated_store)

    papers = resolver.resolve([PAPER_A, PAPER_B])

    assert len(papers) == 2
    assert papers[0].document_id == PAPER_A
    assert papers[1].document_id == PAPER_B
    assert papers[0].indexed_chunks == 3
    assert papers[1].indexed_chunks == 5


def test_requested_order_preserved(populated_store):
    resolver = DocumentIdentityResolver(populated_store)

    papers = resolver.resolve([PAPER_B, PAPER_A])

    assert [paper.document_id for paper in papers] == [
        PAPER_B,
        PAPER_A,
    ]


def test_document_scope_isolation(populated_store):
    resolver = DocumentIdentityResolver(populated_store)

    paper = resolver.resolve_document(PAPER_B)

    assert paper.indexed_chunks == 5
    assert paper.filename == "tensor-product-attention.pdf"


def test_missing_document(populated_store):
    resolver = DocumentIdentityResolver(populated_store)

    with pytest.raises(DocumentNotFoundError) as error:
        resolver.resolve_document(PAPER_C)

    assert error.value.document_id == PAPER_C


def test_missing_selected_paper_rejects_comparison(populated_store):
    resolver = DocumentIdentityResolver(populated_store)

    with pytest.raises(DocumentNotFoundError):
        resolver.resolve([PAPER_A, PAPER_C])


def test_document_id_whitespace_normalized():
    assert DocumentIdentityResolver.validate_document_id(f"  {PAPER_A}  ") == PAPER_A


@pytest.mark.parametrize(
    "document_id",
    [
        "",
        " ",
        "a" * 63,
        "a" * 65,
        "A" * 64,
        "g" * 64,
        "../paper.pdf",
        None,
        123,
        [],
    ],
)
def test_invalid_document_identifiers(document_id):
    with pytest.raises(InvalidDocumentSelectionError):
        DocumentIdentityResolver.validate_document_id(document_id)


@pytest.mark.parametrize(
    "document_ids",
    [
        [],
        [PAPER_A],
        [PAPER_A] * 6,
        [PAPER_A, PAPER_A],
        [PAPER_A, f" {PAPER_A} "],
        [PAPER_A, "invalid"],
        None,
        PAPER_A,
        (PAPER_A, PAPER_B),
    ],
)
def test_invalid_document_selections(document_ids):
    with pytest.raises(InvalidDocumentSelectionError):
        DocumentIdentityResolver.validate_selection(document_ids)


@pytest.mark.parametrize("count", [2, 3, 4, 5])
def test_supported_selection_sizes(count):
    document_ids = [character * 64 for character in "abcde"[:count]]

    assert DocumentIdentityResolver.validate_selection(document_ids) == document_ids


def test_invalid_selection_does_not_query_database():
    store = make_mock_store()
    resolver = DocumentIdentityResolver(store)

    with pytest.raises(InvalidDocumentSelectionError):
        resolver.resolve([PAPER_A, PAPER_A])

    store.count_document_points.assert_not_called()
    store.client.scroll.assert_not_called()


def test_metadata_only_retrieval():
    store = make_mock_store()
    resolver = DocumentIdentityResolver(store)

    resolver.resolve_document(PAPER_A)

    arguments = store.client.scroll.call_args.kwargs

    assert arguments["with_payload"] == [
        "document_id",
        "filename",
    ]
    assert arguments["with_vectors"] is False
    assert arguments["collection_name"] == "test_collection"

    condition = arguments["scroll_filter"].must[0]

    assert condition.key == "document_id"
    assert condition.match.value == PAPER_A


def test_zero_count_skips_metadata_lookup():
    store = make_mock_store(count=0)
    resolver = DocumentIdentityResolver(store)

    with pytest.raises(DocumentNotFoundError):
        resolver.resolve_document(PAPER_A)

    store.client.scroll.assert_not_called()


def test_negative_count_rejected():
    store = make_mock_store(count=-1)
    resolver = DocumentIdentityResolver(store)

    with pytest.raises(
        DocumentMetadataError,
        match="Invalid indexed chunk count",
    ):
        resolver.resolve_document(PAPER_A)


def test_cross_document_metadata_rejected():
    store = make_mock_store()

    store.client.scroll.return_value = (
        [make_record(document_id=PAPER_B)],
        None,
    )

    resolver = DocumentIdentityResolver(store)

    with pytest.raises(
        DocumentMetadataError,
        match="identity mismatch",
    ):
        resolver.resolve_document(PAPER_A)


@pytest.mark.parametrize(
    "filename",
    [
        None,
        "",
        "   ",
        123,
        [],
        "x" * 1025,
    ],
)
def test_invalid_indexed_filename(filename):
    store = make_mock_store()

    store.client.scroll.return_value = (
        [make_record(filename=filename)],
        None,
    )

    resolver = DocumentIdentityResolver(store)

    with pytest.raises(
        DocumentMetadataError,
        match="filename is invalid",
    ):
        resolver.resolve_document(PAPER_A)


def test_missing_payload_rejected():
    store = make_mock_store()

    store.client.scroll.return_value = (
        [SimpleNamespace(id=1, payload=None)],
        None,
    )

    resolver = DocumentIdentityResolver(store)

    with pytest.raises(DocumentMetadataError):
        resolver.resolve_document(PAPER_A)


def test_inconsistent_filenames_rejected():
    store = make_mock_store(count=2)

    store.client.scroll.return_value = (
        [
            make_record(point_id=1, filename="first.pdf"),
            make_record(point_id=2, filename="second.pdf"),
        ],
        None,
    )

    resolver = DocumentIdentityResolver(store)

    with pytest.raises(
        DocumentMetadataError,
        match="Inconsistent filenames",
    ):
        resolver.resolve_document(PAPER_A)


def test_duplicate_point_rejected():
    store = make_mock_store(count=2)

    store.client.scroll.return_value = (
        [make_record(), make_record()],
        None,
    )

    resolver = DocumentIdentityResolver(store)

    with pytest.raises(
        DocumentMetadataError,
        match="Duplicate indexed point",
    ):
        resolver.resolve_document(PAPER_A)


def test_fewer_records_than_count_rejected():
    store = make_mock_store(count=2)
    resolver = DocumentIdentityResolver(store)

    with pytest.raises(
        DocumentMetadataError,
        match="count changed",
    ):
        resolver.resolve_document(PAPER_A)


def test_more_records_than_count_rejected():
    store = make_mock_store(count=1)

    store.client.scroll.return_value = (
        [
            make_record(point_id=1),
            make_record(point_id=2),
        ],
        None,
    )

    resolver = DocumentIdentityResolver(store)

    with pytest.raises(
        DocumentMetadataError,
        match="count changed",
    ):
        resolver.resolve_document(PAPER_A)


def test_empty_metadata_rejected():
    store = make_mock_store(count=1)
    store.client.scroll.return_value = ([], None)

    resolver = DocumentIdentityResolver(store)

    with pytest.raises(DocumentMetadataError):
        resolver.resolve_document(PAPER_A)


def test_paginated_metadata_resolution():
    store = make_mock_store(count=3)

    store.client.scroll.side_effect = [
        ([make_record(point_id=1)], 2),
        ([make_record(point_id=2)], 3),
        ([make_record(point_id=3)], None),
    ]

    resolver = DocumentIdentityResolver(store)

    paper = resolver.resolve_document(PAPER_A)

    assert paper.indexed_chunks == 3
    assert store.client.scroll.call_count == 3

    offsets = [call.kwargs["offset"] for call in store.client.scroll.call_args_list]

    assert offsets == [None, 2, 3]


def test_repeated_pagination_offset_rejected():
    store = make_mock_store(count=3)

    store.client.scroll.side_effect = [
        ([make_record(point_id=1)], 2),
        ([make_record(point_id=2)], 2),
    ]

    resolver = DocumentIdentityResolver(store)

    with pytest.raises(
        DocumentMetadataError,
        match="Invalid metadata pagination",
    ):
        resolver.resolve_document(PAPER_A)


def test_empty_intermediate_page_rejected():
    store = make_mock_store(count=2)

    store.client.scroll.return_value = ([], 2)

    resolver = DocumentIdentityResolver(store)

    with pytest.raises(
        DocumentMetadataError,
        match="Invalid metadata pagination",
    ):
        resolver.resolve_document(PAPER_A)


def test_real_qdrant_pagination(
    populated_store,
    monkeypatch,
):
    resolver = DocumentIdentityResolver(populated_store)

    monkeypatch.setattr(
        resolver,
        "SCROLL_BATCH_SIZE",
        2,
    )

    paper = resolver.resolve_document(PAPER_B)

    assert paper.indexed_chunks == 5
    assert paper.filename == "tensor-product-attention.pdf"


def test_count_infrastructure_error_propagates():
    store = make_mock_store()

    store.count_document_points.side_effect = ConnectionError("Database unavailable")

    resolver = DocumentIdentityResolver(store)

    with pytest.raises(ConnectionError):
        resolver.resolve_document(PAPER_A)


def test_scroll_infrastructure_error_propagates():
    store = make_mock_store()

    store.client.scroll.side_effect = ConnectionError("Database unavailable")

    resolver = DocumentIdentityResolver(store)

    with pytest.raises(ConnectionError):
        resolver.resolve_document(PAPER_A)


def test_resolution_does_not_modify_collection():
    store = make_mock_store()
    resolver = DocumentIdentityResolver(store)

    resolver.resolve_document(PAPER_A)

    store.ensure_collection.assert_not_called()
    store.client.upsert.assert_not_called()
    store.client.delete.assert_not_called()
    store.client.create_collection.assert_not_called()
