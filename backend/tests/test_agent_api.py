from unittest.mock import Mock

import pytest
from google.genai import errors
from qdrant_client.http.exceptions import ResponseHandlingException

from app.agents.adaptive_nodes import AdaptiveResearchNodes
from app.agents.graph import build_research_graph
from app.agents.tool_result import ResearchToolResult
from app.main import app
from app.models.agent import AgentTool
from app.models.rag import RAGResponse, RAGSource
from app.multimodal.asset_store import VisualStorageError
from app.services.agent_provider import get_research_agent_service
from app.services.agent_service import (
    AgentExecutionError,
    ResearchAgentService,
)
from app.services.llm_service import LLMGenerationError
from tests.workspace_client import WorkspaceClient

pytestmark = pytest.mark.usefixtures("signed_in_fixture")

ENDPOINT = "/api/v1/agent/ask"
QUESTION = "Explain attention."


@pytest.fixture
def service():
    return Mock(spec=ResearchAgentService)


@pytest.fixture
def client(service):
    app.dependency_overrides[get_research_agent_service] = (
        lambda: service
    )

    try:
        with WorkspaceClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.pop(
            get_research_agent_service,
            None,
        )


def make_tool_result(status="answered"):
    sources = []

    if status == "answered":
        sources = [
            RAGSource(
                source_id=1,
                chunk_id="chunk-1",
                document_id="doc-1",
                filename="research.pdf",
                page_number=3,
                text="Attention combines relevant information.",
                score=0.85,
                citation="research.pdf, page 3",
            )
        ]

    response = RAGResponse(
        question=QUESTION,
        answer=(
            "Attention combines information [1]."
            if status == "answered"
            else "Rejected internal research content."
        ),
        model="offline-test-model",
        status=status,
        sources=sources,
        retrieved_chunks=len(sources),
        used_chunks=len(sources),
    )

    return ResearchToolResult(
        tool=AgentTool.TEXT_RAG,
        text_response=response,
        execution_time_ms=0,
    )


def configure_service(service, *statuses):
    executor = Mock()

    executor.execute.side_effect = [
        make_tool_result(status)
        for status in statuses
    ]

    graph = build_research_graph(
        AdaptiveResearchNodes(executor=executor)
    )

    actual_service = ResearchAgentService(graph=graph)

    service.ask.side_effect = actual_service.ask

    return executor


def request_payload(**overrides):
    payload = {
        "query": QUESTION,
        "document_ids": ["doc-1"],
    }

    payload.update(overrides)

    return payload


def test_successful_http_request(client, service):
    executor = configure_service(service, "answered")

    response = client.post(
        ENDPOINT,
        json=request_payload(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "answered"
    assert data["tool"] == "text_rag"
    assert data["attempts"] == 1
    assert data["cited_source_ids"] == [1]
    assert data["sources"][0]["modality"] == "text"
    assert data["trace"][-1]["node"] == "finalize"
    assert executor.execute.call_count == 1


def test_corrective_retrieval_over_http(client, service):
    executor = configure_service(
        service,
        "insufficient_evidence",
        "answered",
    )

    response = client.post(
        ENDPOINT,
        json=request_payload(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "answered"
    assert data["attempts"] == 2
    assert executor.execute.call_count == 2

    assert any(
        event["node"] == "correct_retrieval"
        for event in data["trace"]
    )


def test_insufficient_evidence_over_http(client, service):
    configure_service(
        service,
        "insufficient_evidence",
        "insufficient_evidence",
    )

    response = client.post(
        ENDPOINT,
        json=request_payload(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "insufficient_evidence"
    assert data["sources"] == []
    assert data["cited_source_ids"] == []
    assert "Rejected internal" not in response.text


def test_invalid_citations_over_http(client, service):
    executor = configure_service(
        service,
        "invalid_citations",
    )

    response = client.post(
        ENDPOINT,
        json=request_payload(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "failed"
    assert data["sources"] == []
    assert executor.execute.call_count == 1
    assert "Rejected internal" not in response.text


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": ""},
        {"query": "   "},
        {"query": "x" * 2001},
        {"query": QUESTION, "top_k": 0},
        {"query": QUESTION, "top_k": 21},
        {"query": QUESTION, "visual_top_k": 0},
        {"query": QUESTION, "visual_top_k": 11},
        {"query": QUESTION, "max_attempts": 0},
        {"query": QUESTION, "max_attempts": 4},
        {"query": QUESTION, "document_ids": [" "]},
        {"query": QUESTION, "document_ids": "doc-1"},
    ],
)
def test_invalid_request_rejected(
    client,
    service,
    payload,
):
    response = client.post(
        ENDPOINT,
        json=payload,
    )

    assert response.status_code == 422
    service.ask.assert_not_called()


@pytest.mark.parametrize(
    ("exception", "status_code", "detail"),
    [
        (
            errors.ClientError(
                429,
                {"error": {"message": "private quota detail"}},
            ),
            429,
            "Gemini API quota or rate limit exceeded.",
        ),
        (
            errors.ServerError(
                503,
                {"error": {"message": "private server detail"}},
            ),
            503,
            "The generation service is temporarily unavailable.",
        ),
        (
            ResponseHandlingException(
                RuntimeError("private database detail")
            ),
            503,
            "Vector database unavailable.",
        ),
        (
            VisualStorageError("private storage detail"),
            503,
            "Scientific visual evidence is unavailable.",
        ),
        (
            LLMGenerationError("private generation detail"),
            502,
            "The LLM returned an invalid response.",
        ),
        (
            AgentExecutionError("private execution detail"),
            500,
            "Research agent execution failed.",
        ),
    ],
)
def test_infrastructure_error_mapping(
    client,
    service,
    exception,
    status_code,
    detail,
):
    service.ask.side_effect = exception

    response = client.post(
        ENDPOINT,
        json=request_payload(),
    )

    assert response.status_code == status_code
    assert detail in response.json()["detail"]
    assert "private" not in response.text


def test_openapi_contract(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200

    operation = response.json()["paths"][ENDPOINT]["post"]

    request_schema = operation["requestBody"]["content"][
        "application/json"
    ]["schema"]

    response_schema = operation["responses"]["200"]["content"][
        "application/json"
    ]["schema"]

    assert request_schema["$ref"].endswith("/AgentRequest")
    assert response_schema["$ref"].endswith("/AgentResponse")


def test_get_method_not_allowed(client, service):
    response = client.get(ENDPOINT)

    assert response.status_code == 405
    service.ask.assert_not_called()
