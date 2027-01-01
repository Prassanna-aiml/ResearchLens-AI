import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from google.genai import types
from qdrant_client import QdrantClient, models

from app.comparison.document_resolver import DocumentIdentityResolver
from app.comparison.generation_service import ComparisonGenerationService
from app.comparison.paper_retrieval import IndependentPaperRetriever
from app.main import app
from app.retrieval.retrieval_router import RetrievalRouter
from app.retrieval.semantic_search import SemanticSearchService
from app.retrieval.vector_store import VectorStore
from app.services.comparison_provider import get_comparison_service
from app.services.comparison_service import ComparisonService
from tests.workspace_client import WorkspaceClient

pytestmark = pytest.mark.usefixtures("signed_in_fixture")

PAPER_A = "a" * 64
PAPER_B = "b" * 64
PAPER_C = "c" * 64

ENDPOINT = "/api/v1/research/compare"

DOCUMENTS = {
    PAPER_A: (
        "transformer.pdf",
        (
            "The Transformer uses multi-head attention "
            "and an encoder-decoder architecture."
        ),
    ),
    PAPER_B: (
        "tensor-attention.pdf",
        "Tensor product attention factorizes query, key and value representations.",
    ),
    PAPER_C: (
        "unrelated.pdf",
        "This unrelated paper studies image segmentation.",
    ),
}


@pytest.fixture
def store():
    client = QdrantClient(":memory:")

    vector_store = VectorStore(
        client=client,
        collection_name="comparison_integration",
    )

    vector_store.ensure_collection()

    points = []

    for document_id, (filename, text) in DOCUMENTS.items():
        chunk_id = f"{document_id}-chunk-0"

        points.append(
            models.PointStruct(
                id=vector_store.generate_point_id(chunk_id),
                vector=[1.0] + [0.0] * (vector_store.dimension - 1),
                payload={
                    "document_id": document_id,
                    "filename": filename,
                    "chunk_id": chunk_id,
                    "page_number": 1,
                    "chunk_index": 0,
                    "text": text,
                    "token_count": 20,
                    "character_count": len(text),
                    "start_token": 0,
                    "end_token": 20,
                    "section": None,
                },
            )
        )

    client.upsert(
        collection_name=vector_store.collection_name,
        points=points,
        wait=True,
    )

    try:
        yield vector_store
    finally:
        client.close()


@pytest.fixture
def provider_client():
    client = Mock()

    def generate(**kwargs):
        context = json.loads(kwargs["contents"])

        findings = []
        source_ids = []

        for paper in context["papers"]:
            evidence = paper["evidence"][0]
            source_id = evidence["source_id"]

            findings.append(
                {
                    "document_id": paper["document_id"],
                    "status": "supported",
                    "finding": evidence["text"],
                    "source_ids": [source_id],
                }
            )

            source_ids.append(source_id)

        result = {
            "comparisons": [
                {
                    "dimension": "architecture",
                    "findings": findings,
                    "comparability": "comparable",
                    "synthesis": (
                        "The papers describe different attention architectures."
                    ),
                    "source_ids": source_ids,
                    "limitations": [],
                }
            ],
            "summary": "Both attention architectures were identified.",
            "limitations": [],
        }

        return SimpleNamespace(
            text=json.dumps(result),
            candidates=[
                SimpleNamespace(
                    finish_reason=types.FinishReason.STOP,
                )
            ],
            usage_metadata=SimpleNamespace(
                prompt_token_count=500,
                candidates_token_count=200,
                total_token_count=700,
            ),
        )

    client.models.generate_content.side_effect = generate

    return client


@pytest.fixture
def comparison_service(store, provider_client):
    embeddings = Mock()

    embeddings.embed_query.return_value = [1.0] + [0.0] * (store.dimension - 1)

    semantic = SemanticSearchService(
        embedding_service=embeddings,
        vector_store=store,
    )

    router = RetrievalRouter(
        semantic_service=semantic,
    )

    return ComparisonService(
        document_resolver=DocumentIdentityResolver(store),
        paper_retriever=IndependentPaperRetriever(
            retrieval_router=router,
            max_workers=1,
        ),
        generation_service=ComparisonGenerationService(
            client_factory=lambda: provider_client,
            model="integration-test-model",
        ),
    )


@pytest.fixture
def client(comparison_service):
    previous = app.dependency_overrides.copy()

    app.dependency_overrides[get_comparison_service] = lambda: comparison_service

    try:
        with WorkspaceClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)


@pytest.fixture
def payload():
    return {
        "query": "Compare the attention architectures.",
        "document_ids": [PAPER_A, PAPER_B],
        "dimensions": ["architecture"],
        "retrieval_strategy": "semantic",
        "top_k_per_paper": 3,
        "score_threshold": 0.0,
    }


def test_end_to_end_comparison(
    client,
    payload,
    provider_client,
):
    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["status"] == "answered"
    assert data["generation_performed"]
    assert len(data["papers"]) == 2
    assert len(data["comparisons"]) == 1
    assert len(data["sources"]) == 2
    assert data["usage"]["total_tokens"] == 700

    provider_client.models.generate_content.assert_called_once()


def test_document_scope_isolation(client, payload):
    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200, response.text

    data = response.json()

    assert {source["document_id"] for source in data["sources"]} == {PAPER_A, PAPER_B}

    assert PAPER_C not in response.text
    assert "image segmentation" not in response.text


def test_citation_ownership(client, payload):
    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200, response.text

    data = response.json()

    registry = {source["source_id"]: source for source in data["sources"]}

    for comparison in data["comparisons"]:
        for finding in comparison["findings"]:
            for source_id in finding["source_ids"]:
                assert registry[source_id]["document_id"] == finding["document_id"]


def test_reversed_paper_order(client, payload):
    payload["document_ids"] = [PAPER_B, PAPER_A]

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200, response.text

    data = response.json()

    assert [paper["document_id"] for paper in data["papers"]] == [PAPER_B, PAPER_A]


def test_missing_paper(
    client,
    payload,
    provider_client,
):
    payload["document_ids"] = [PAPER_A, "d" * 64]

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 404

    provider_client.models.generate_content.assert_not_called()


def test_empty_retrieval_abstains(
    client,
    payload,
    comparison_service,
    provider_client,
    store,
):
    semantic = (
        comparison_service.paper_retriever.retrieval_router.get_semantic_service()
    )

    semantic.embedding_service.embed_query.return_value = [0.0, 1.0] + [0.0] * (
        store.dimension - 2
    )

    payload["score_threshold"] = 0.9

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["status"] == "insufficient_evidence"
    assert data["generation_performed"] is False
    assert data["sources"] == []
    assert data["usage"]["total_tokens"] == 0

    provider_client.models.generate_content.assert_not_called()


def test_comparison_does_not_modify_index(
    client,
    payload,
    store,
):
    before = store.count_points()

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200, response.text
    assert store.count_points() == before == 3


def test_evidence_counts(client, payload):
    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200, response.text

    for evidence in response.json()["evidence"]:
        assert evidence["retrieved_chunks"] == 1
        assert evidence["context_chunks"] == 1
        assert evidence["cited_chunks"] == 1


def test_invalid_generated_citation(
    client,
    payload,
    provider_client,
):
    original = provider_client.models.generate_content.side_effect

    def generate_invalid(**kwargs):
        result = original(**kwargs)

        data = json.loads(result.text)

        comparison = data["comparisons"][0]

        comparison["findings"][0]["source_ids"] = [2]
        comparison["findings"][1]["source_ids"] = [1]

        result.text = json.dumps(data)

        return result

    provider_client.models.generate_content.side_effect = generate_invalid

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["status"] == "invalid_citations"
    assert data["sources"] == []
    assert data["comparisons"] == []
