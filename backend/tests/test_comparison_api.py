import runpy
from unittest.mock import Mock

import pytest

from app.comparison.context_builder import ComparisonContextError
from app.comparison.document_resolver import (
    DocumentMetadataError,
    DocumentNotFoundError,
    InvalidDocumentSelectionError,
)
from app.comparison.evidence_allocator import EvidenceAllocationError
from app.comparison.evidence_assessor import ComparisonEvidenceError
from app.comparison.generation_prompt import ComparisonPromptError
from app.comparison.generation_service import ComparisonGenerationError
from app.comparison.paper_retrieval import ComparisonRetrievalError
from app.main import app
from app.models.comparison import ComparisonRequest
from app.services.comparison_provider import get_comparison_service
from tests.workspace_client import WorkspaceClient

pytestmark = pytest.mark.usefixtures("signed_in_fixture")

helpers = runpy.run_path("tests/test_comparison_service.py")

build_service = helpers["build_service"]

PAPER_A = helpers["PAPER_A"]
PAPER_B = helpers["PAPER_B"]

ENDPOINT = "/api/v1/research/compare"


@pytest.fixture
def payload():
    return {
        "query": "Compare the architecture of these papers.",
        "document_ids": [PAPER_A, PAPER_B],
        "dimensions": ["architecture"],
    }


@pytest.fixture
def service():
    return Mock()


@pytest.fixture
def client(service):
    previous = app.dependency_overrides.copy()

    app.dependency_overrides[get_comparison_service] = lambda: service

    try:
        with WorkspaceClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)


def test_comparison_endpoint_success(
    client,
    service,
    payload,
):
    request = ComparisonRequest.model_validate(payload)

    service.compare.return_value = build_service().compare(request)

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "answered"
    assert data["generation_performed"] is True
    assert len(data["papers"]) == 2
    assert len(data["sources"]) == 2
    assert len(data["comparisons"]) == 1
    assert data["exchange_id"]
    history = client.get("/api/v1/workspace/exchanges")
    assert history.status_code == 200
    [saved] = history.json()
    assert saved["id"] == data["exchange_id"]
    assert saved["mode"] == "comparison"
    assert saved["answer"] == data

    service.compare.assert_called_once_with(request)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("query", ""),
        ("query", "   "),
        ("document_ids", []),
        ("document_ids", [PAPER_A]),
        ("document_ids", [PAPER_A, PAPER_A]),
        ("document_ids", ["invalid", PAPER_B]),
        ("document_ids", ["A" * 64, PAPER_B]),
        ("dimensions", []),
        ("dimensions", ["invalid"]),
        ("dimensions", ["architecture", "architecture"]),
        ("top_k_per_paper", 0),
        ("top_k_per_paper", 11),
        ("retrieval_strategy", "invalid"),
        ("score_threshold", 2.0),
    ],
)
def test_invalid_request(
    client,
    service,
    payload,
    field,
    value,
):
    payload[field] = value

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 422

    service.compare.assert_not_called()


@pytest.mark.parametrize(
    "field",
    ["query", "document_ids"],
)
def test_missing_required_field(
    client,
    service,
    payload,
    field,
):
    payload.pop(field)

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 422

    service.compare.assert_not_called()


@pytest.mark.parametrize(
    ("exception", "expected_status"),
    [
        (DocumentNotFoundError(PAPER_A), 404),
        (InvalidDocumentSelectionError("private detail"), 422),
        (DocumentMetadataError("private detail"), 503),
        (ComparisonRetrievalError("private detail"), 503),
        (ComparisonGenerationError("private detail"), 502),
        (ComparisonEvidenceError("private detail"), 502),
        (EvidenceAllocationError("private detail"), 500),
        (ComparisonContextError("private detail"), 500),
        (ComparisonPromptError("private detail"), 500),
    ],
)
def test_sanitized_pipeline_errors(
    client,
    service,
    payload,
    exception,
    expected_status,
):
    service.compare.side_effect = exception

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == expected_status
    assert "private detail" not in response.text
    assert PAPER_A not in response.text
    assert "detail" in response.json()


def test_unknown_request_field(
    client,
    service,
    payload,
):
    payload["unexpected"] = True

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 422

    service.compare.assert_not_called()


def test_get_method_not_allowed(client):
    response = client.get(ENDPOINT)

    assert response.status_code == 405


def test_openapi_registration(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200

    operation = response.json()["paths"][ENDPOINT]["post"]

    assert "Research Comparison" in operation["tags"]
    assert "200" in operation["responses"]
    assert "422" in operation["responses"]


@pytest.mark.parametrize(
    ("code", "expected_status"),
    [
        (429, 429),
        (400, 503),
        (500, 503),
        (503, 503),
    ],
)
def test_gemini_api_errors(
    client,
    service,
    payload,
    code,
    expected_status,
):
    from google.genai import errors

    service.compare.side_effect = errors.APIError(
        code,
        {
            "error": {
                "code": code,
                "message": "Private provider error.",
            }
        },
    )

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == expected_status
    assert "Private provider error." not in response.text
    assert "detail" in response.json()


def test_qdrant_connection_error(
    client,
    service,
    payload,
):
    from qdrant_client.http.exceptions import (
        ResponseHandlingException,
    )

    service.compare.side_effect = ResponseHandlingException(
        RuntimeError("Private database connection details.")
    )

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 503
    assert "Private database connection details." not in response.text


def test_qdrant_unexpected_response(
    client,
    service,
    payload,
):
    from qdrant_client.http.exceptions import UnexpectedResponse

    service.compare.side_effect = UnexpectedResponse(
        status_code=503,
        reason_phrase="Service Unavailable",
        content=b"Private database response.",
        headers={},
    )

    response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 503
    assert "Private database response." not in response.text
