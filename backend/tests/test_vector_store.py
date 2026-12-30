import pytest
from qdrant_client import QdrantClient, models

from app.core.config import settings
from app.models.embedding import (
    EmbeddedChunk,
    EmbeddingResult,
)
from app.retrieval.vector_store import VectorStore


@pytest.fixture
def vector_store():
    client = QdrantClient(":memory:")

    store = VectorStore(
        client=client,
        collection_name="test_researchlens",
    )

    yield store

    client.close()


def make_embedding_result(
    document_id="test-document",
    count=3,
):
    chunks = []

    for index in range(count):
        text = f"Research paper chunk {index}."

        chunks.append(
            EmbeddedChunk(
                chunk_id=f"{document_id}-{index}",
                document_id=document_id,
                filename="research.pdf",
                page_number=1,
                chunk_index=index,
                text=text,
                token_count=5,
                character_count=len(text),
                start_token=index * 5,
                end_token=(index + 1) * 5,
                embedding=[1.0] + [0.0] * 383,
            )
        )

    return EmbeddingResult(
        document_id=document_id,
        filename="research.pdf",
        model_name=settings.EMBEDDING_MODEL,
        embedding_dimension=384,
        total_embeddings=count,
        embeddings=chunks,
    )


def test_collection_creation(vector_store):
    vector_store.ensure_collection()

    assert vector_store.client.collection_exists(vector_store.collection_name)


def test_collection_configuration(vector_store):
    vector_store.ensure_collection()

    collection = vector_store.client.get_collection(vector_store.collection_name)

    config = collection.config.params.vectors

    assert config.size == 384
    assert config.distance == models.Distance.COSINE


def test_collection_initialization_idempotent(vector_store):
    vector_store.ensure_collection()
    vector_store.ensure_collection()

    assert vector_store.count_points() == 0


def test_document_indexing(vector_store):
    result = vector_store.index_document(make_embedding_result())

    assert result.total_indexed == 3
    assert result.status == "indexed"
    assert vector_store.count_points() == 3


def test_duplicate_indexing(vector_store):
    result = make_embedding_result()

    vector_store.index_document(result)
    vector_store.index_document(result)

    assert vector_store.count_points() == 3


def test_document_filtering(vector_store):
    vector_store.index_document(make_embedding_result("document-a", 3))

    vector_store.index_document(make_embedding_result("document-b", 2))

    assert vector_store.count_points() == 5

    assert vector_store.count_document_points("document-a") == 3

    assert vector_store.count_document_points("document-b") == 2


def test_deterministic_point_id(vector_store):
    first = vector_store.generate_point_id("chunk-123")

    second = vector_store.generate_point_id("chunk-123")

    assert first == second


def test_payload_preservation(vector_store):
    result = make_embedding_result()

    vector_store.index_document(result)

    points = vector_store.client.retrieve(
        collection_name=vector_store.collection_name,
        ids=[vector_store.generate_point_id(result.embeddings[0].chunk_id)],
        with_payload=True,
    )

    payload = points[0].payload

    assert payload["document_id"] == "test-document"
    assert payload["filename"] == "research.pdf"
    assert payload["page_number"] == 1
    assert payload["text"] == result.embeddings[0].text


def test_invalid_embedding_dimension(vector_store):
    result = make_embedding_result()

    result.embedding_dimension = 128

    with pytest.raises(ValueError):
        vector_store.index_document(result)


def test_empty_embedding_result(vector_store):
    result = make_embedding_result(count=0)

    with pytest.raises(ValueError):
        vector_store.index_document(result)
