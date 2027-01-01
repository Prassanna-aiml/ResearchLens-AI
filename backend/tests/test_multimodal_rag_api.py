from unittest.mock import Mock

import pytest

from app.api.routes.multimodal_rag import (
    get_multimodal_rag_service,
)
from app.main import app
from app.models.multimodal_response import MultimodalRAGResponse
from app.multimodal.asset_store import VisualStorageError
from app.services.llm_service import LLMGenerationError
from tests.workspace_client import WorkspaceClient

pytestmark = pytest.mark.usefixtures("signed_in_fixture")

ENDPOINT = "/api/v1/rag/multimodal/ask"


@pytest.fixture
def api_dependencies():
    service = Mock()

    def answer(request):
        return MultimodalRAGResponse(
            question=request.query,
            answer="Insufficient evidence.",
            model="test-model",
            status="insufficient_evidence",
            retrieval_strategy=request.retrieval_strategy,
            visual_strategy=request.visual_strategy,
            visual_enabled=request.include_visuals,
            sources=[],
            cited_source_ids=[],
            retrieved_text_chunks=0,
            retrieved_visual_assets=0,
            context_text_sources=0,
            context_visual_sources=0,
            used_text_sources=0,
            used_visual_sources=0,
            skipped_text_sources=0,
            skipped_visual_sources=0,
            total_image_bytes=0,
            retrieval_time_ms=1.0,
            context_time_ms=0.1,
            generation_time_ms=0,
            total_time_ms=1.1,
            generation_performed=False,
        )

    service.ask.side_effect = answer

    app.dependency_overrides[
        get_multimodal_rag_service
    ] = lambda: service

    try:
        with WorkspaceClient(app) as client:
            yield client, service
    finally:
        app.dependency_overrides.pop(
            get_multimodal_rag_service,
            None,
        )


def test_multimodal_endpoint(api_dependencies):
    client, service = api_dependencies

    response = client.post(
        ENDPOINT,
        json={"query": "Explain Figure 1."},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["question"] == "Explain Figure 1."
    assert data["visual_enabled"] is True
    assert data["retrieval_strategy"] == "reranked"
    assert data["visual_strategy"] == "dense"
    assert data["status"] == "insufficient_evidence"

    service.ask.assert_called_once()


def test_text_only_request(api_dependencies):
    client, service = api_dependencies

    response = client.post(
        ENDPOINT,
        json={
            "query": "Explain attention.",
            "include_visuals": False,
        },
    )

    assert response.status_code == 200
    assert response.json()["visual_enabled"] is False

    request = service.ask.call_args.args[0]
    assert request.include_visuals is False


def test_document_scope_preserved(api_dependencies):
    client, service = api_dependencies

    response = client.post(
        ENDPOINT,
        json={
            "query": "Explain Figure 1.",
            "document_ids": ["document-a", "document-b"],
        },
    )

    assert response.status_code == 200

    request = service.ask.call_args.args[0]

    assert request.document_ids == [
        "document-a",
        "document-b",
    ]


@pytest.mark.parametrize(
    "strategy",
    ["dense", "bm25", "hybrid_rrf"],
)
def test_visual_retrieval_strategies(
    api_dependencies,
    strategy,
):
    client, service = api_dependencies

    response = client.post(
        ENDPOINT,
        json={
            "query": "Explain Figure 1.",
            "visual_strategy": strategy,
        },
    )

    assert response.status_code == 200
    assert response.json()["visual_strategy"] == strategy

    request = service.ask.call_args.args[0]
    assert request.visual_strategy == strategy


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": ""},
        {"query": "   "},
        {"query": "Explain.", "visual_top_k": 0},
        {"query": "Explain.", "visual_top_k": 11},
        {"query": "Explain.", "visual_strategy": "unknown"},
        {
            "query": "Explain.",
            "visual_top_k": 5,
            "visual_candidate_top_k": 2,
        },
    ],
)
def test_invalid_request(api_dependencies, payload):
    client, service = api_dependencies

    response = client.post(
        ENDPOINT,
        json=payload,
    )

    assert response.status_code == 422
    service.ask.assert_not_called()


@pytest.mark.parametrize(
    ("exception", "expected_status"),
    [
        (VisualStorageError("Private storage path"), 503),
        (LLMGenerationError("Private model error"), 502),
        (ValueError("Private validation error"), 422),
    ],
)
def test_service_error_mapping(
    api_dependencies,
    exception,
    expected_status,
):
    client, service = api_dependencies

    service.ask.side_effect = exception

    response = client.post(
        ENDPOINT,
        json={"query": "Explain Figure 1."},
    )

    assert response.status_code == expected_status
    assert "Private" not in response.text


def test_openapi_registration(api_dependencies):
    client, _ = api_dependencies

    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert ENDPOINT in paths
    assert "/api/v1/rag/ask" in paths
    assert "/api/v1/documents/upload" in paths

    assert "post" in paths[ENDPOINT]
