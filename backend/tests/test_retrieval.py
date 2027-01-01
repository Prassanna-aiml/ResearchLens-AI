from unittest.mock import Mock

import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient, models

from app.api.routes import search
from app.main import app
from app.models.retrieval import SearchRequest
from app.retrieval.semantic_search import (
    SemanticSearchService,
)
from app.retrieval.vector_store import VectorStore
from tests.workspace_client import WorkspaceClient

pytestmark = pytest.mark.usefixtures("signed_in_fixture")


@pytest.fixture
def search_service():
    client = QdrantClient(":memory:")

    store = VectorStore(
        client=client,
        collection_name="test_retrieval",
    )

    store.ensure_collection()

    vectors = [
        [1.0, 0.0] + [0.0] * 382,
        [0.8, 0.6] + [0.0] * 382,
        [0.0, 1.0] + [0.0] * 382,
    ]

    documents = [
        ("document-a", "Multi-head attention mechanism."),
        ("document-a", "Scaled dot-product attention."),
        ("document-b", "Cricket is an outdoor sport."),
    ]

    points = []

    for index, (document_id, text) in enumerate(documents):
        chunk_id = f"chunk-{index}"

        points.append(
            models.PointStruct(
                id=store.generate_point_id(chunk_id),
                vector=vectors[index],
                payload={
                    "chunk_id": chunk_id,
                    "document_id": document_id,
                    "filename": f"{document_id}.pdf",
                    "page_number": index + 1,
                    "chunk_index": index,
                    "text": text,
                },
            )
        )

    client.upsert(
        collection_name=store.collection_name,
        points=points,
        wait=True,
    )

    embedding_service = Mock()

    embedding_service.embed_query.return_value = [1.0] + [0.0] * 383

    service = SemanticSearchService(
        embedding_service=embedding_service,
        vector_store=store,
    )

    yield service

    client.close()


def test_semantic_search(search_service):
    response = search_service.search(SearchRequest(query="attention"))

    assert response.total_results == 2


def test_relevance_ranking(search_service):
    response = search_service.search(SearchRequest(query="attention"))

    assert response.results[0].score > response.results[1].score

    assert response.results[0].chunk_id == "chunk-0"


def test_top_k_limit(search_service):
    response = search_service.search(
        SearchRequest(
            query="attention",
            top_k=1,
        )
    )

    assert response.total_results == 1


def test_document_filter(search_service):
    response = search_service.search(
        SearchRequest(
            query="attention",
            document_ids=["document-a"],
        )
    )

    assert response.total_results == 2

    assert all(result.document_id == "document-a" for result in response.results)


def test_unknown_document(search_service):
    response = search_service.search(
        SearchRequest(
            query="attention",
            document_ids=["unknown-document"],
        )
    )

    assert response.total_results == 0


def test_score_threshold(search_service):
    response = search_service.search(
        SearchRequest(
            query="attention",
            score_threshold=0.95,
        )
    )

    assert response.total_results == 1


def test_citation_generation(search_service):
    response = search_service.search(SearchRequest(query="attention"))

    assert response.results[0].citation == "document-a.pdf, p. 1"


def test_empty_query():
    with pytest.raises(ValidationError):
        SearchRequest(query="   ")


def test_invalid_top_k():
    with pytest.raises(ValidationError):
        SearchRequest(
            query="attention",
            top_k=0,
        )


def test_retrieval_time(search_service):
    response = search_service.search(SearchRequest(query="attention"))

    assert response.retrieval_time_ms >= 0


def test_search_endpoint(search_service, monkeypatch):
    monkeypatch.setattr(
        search,
        "SemanticSearchService",
        lambda: search_service,
    )

    client = WorkspaceClient(app)

    response = client.post(
        "/api/v1/search/semantic",
        json={
            "query": "attention",
            "top_k": 2,
        },
    )

    assert response.status_code == 200
    assert response.json()["total_results"] == 2


def test_invalid_search_endpoint():
    client = WorkspaceClient(app)

    response = client.post(
        "/api/v1/search/semantic",
        json={"query": ""},
    )

    assert response.status_code == 422
