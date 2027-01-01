from unittest.mock import Mock

import pytest
from qdrant_client.http.exceptions import ResponseHandlingException

from app.discovery.arxiv_client import (
    ArxivClientError,
    ArxivRateLimitError,
    ArxivResponseError,
    ArxivResponseTooLargeError,
    ArxivUnavailableError,
)
from app.discovery.atom_parser import ArxivParseError
from app.discovery.identifiers import ArxivIdentifierError
from app.discovery.pdf_downloader import (
    PDFDownloadError,
    PDFDownloadRateLimitError,
    PDFDownloadUnavailableError,
    PDFNotFoundError,
    PDFTooLargeError,
    PDFValidationError,
)
from app.discovery.query_builder import ResearchQueryError
from app.ingestion.pdf_parser import PDFParserError
from app.main import app
from app.models.arxiv_import import ArxivImportResponse
from app.models.discovery import (
    ResearchPaper,
    ResearchSearchResponse,
)
from app.models.document import DocumentUploadResponse
from app.services.arxiv_import_provider import (
    get_arxiv_import_service,
)
from app.services.discovery_provider import (
    get_research_discovery_service,
)
from app.services.document_service import DocumentValidationError
from app.services.ingestion_service import NoIndexableTextError
from tests.workspace_client import WorkspaceClient

pytestmark = pytest.mark.usefixtures("signed_in_fixture")

SEARCH_URL = "/api/v1/research/search"
IMPORT_URL = "/api/v1/research/import"

PAPER_ID = "1706.03762v7"
DOCUMENT_ID = "a" * 64
PRIVATE_ERROR = "private-infrastructure-information"


@pytest.fixture
def paper():
    return ResearchPaper(
        arxiv_id=PAPER_ID,
        title="Attention Is All You Need",
        abstract="A neural network architecture based on attention.",
        authors=[
            {"name": "Ashish Vaswani"},
            {"name": "Noam Shazeer"},
        ],
        published_at="2017-06-12T00:00:00Z",
        updated_at="2023-08-02T00:00:00Z",
        categories=["cs.CL", "cs.LG"],
        primary_category="cs.CL",
        abstract_url=f"https://arxiv.org/abs/{PAPER_ID}",
        pdf_url=f"https://arxiv.org/pdf/{PAPER_ID}",
    )


@pytest.fixture
def search_response(paper):
    return ResearchSearchResponse(
        query="transformer",
        total_results=100,
        start=0,
        max_results=10,
        returned_results=1,
        papers=[paper],
        search_time_ms=120.5,
        cached=False,
    )


@pytest.fixture
def import_response():
    document = DocumentUploadResponse(
        message="Document imported successfully.",
        document_id=DOCUMENT_ID,
        filename=f"{PAPER_ID}.pdf",
        page_count=15,
        total_words=6000,
        total_characters=45000,
        total_images=3,
        metadata={},
        duplicate=False,
        total_chunks=66,
        total_embeddings=66,
        embedding_dimension=384,
        embedding_model=("sentence-transformers/all-MiniLM-L6-v2"),
        total_indexed=66,
        collection_name="test_collection",
        indexing_status="indexed",
    )

    return ArxivImportResponse(
        arxiv_id=PAPER_ID,
        source_url=f"https://arxiv.org/pdf/{PAPER_ID}",
        content_sha256=DOCUMENT_ID,
        size_bytes=2215244,
        download_time_ms=500.0,
        ingestion_time_ms=1000.0,
        total_time_ms=1500.0,
        document=document,
    )


@pytest.fixture
def services(search_response, import_response):
    discovery = Mock()
    importer = Mock()

    discovery.search.return_value = search_response
    importer.import_paper.return_value = import_response

    return discovery, importer


@pytest.fixture
def client(services, monkeypatch):
    monkeypatch.setattr(app, "debug", False)
    monkeypatch.setattr(app, "middleware_stack", None)

    discovery, importer = services

    previous_overrides = app.dependency_overrides.copy()

    app.dependency_overrides[get_research_discovery_service] = lambda: discovery

    app.dependency_overrides[get_arxiv_import_service] = lambda: importer

    try:
        with WorkspaceClient(
            app,
            raise_server_exceptions=False,
        ) as test_client:
            yield test_client

    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)


def test_successful_search(client, services):
    discovery, importer = services

    response = client.post(
        SEARCH_URL,
        json={"query": "transformer"},
    )

    assert response.status_code == 200

    body = response.json()

    assert body["query"] == "transformer"
    assert body["total_results"] == 100
    assert body["returned_results"] == 1
    assert body["cached"] is False
    assert body["has_more"] is True

    paper = body["papers"][0]

    assert paper["arxiv_id"] == PAPER_ID
    assert paper["title"] == "Attention Is All You Need"
    assert len(paper["authors"]) == 2
    assert paper["primary_category"] == "cs.CL"

    discovery.search.assert_called_once()
    importer.import_paper.assert_not_called()


def test_search_parameters_forwarded(client, services):
    discovery, _ = services

    response = client.post(
        SEARCH_URL,
        json={
            "query": "efficient attention",
            "search_mode": "phrase",
            "search_field": "title",
            "categories": ["cs.CL", "cs.LG"],
            "start": 10,
            "max_results": 5,
            "sort_by": "submittedDate",
            "sort_order": "ascending",
        },
    )

    assert response.status_code == 200

    request = discovery.search.call_args.args[0]

    assert request.query == "efficient attention"
    assert request.search_mode.value == "phrase"
    assert request.search_field.value == "title"
    assert request.categories == ["cs.CL", "cs.LG"]
    assert request.start == 10
    assert request.max_results == 5
    assert request.sort_by.value == "submittedDate"
    assert request.sort_order.value == "ascending"


def test_empty_search(client, services):
    discovery, _ = services

    discovery.search.return_value = ResearchSearchResponse(
        query="unknown research topic",
        total_results=0,
        start=0,
        max_results=10,
        returned_results=0,
        papers=[],
        search_time_ms=50.0,
    )

    response = client.post(
        SEARCH_URL,
        json={"query": "unknown research topic"},
    )

    assert response.status_code == 200
    assert response.json()["papers"] == []
    assert response.json()["has_more"] is False


def test_cached_search(client, services, search_response):
    discovery, _ = services

    discovery.search.return_value = search_response.model_copy(
        update={"cached": True, "search_time_ms": 0.1}
    )

    response = client.post(
        SEARCH_URL,
        json={"query": "transformer"},
    )

    assert response.status_code == 200
    assert response.json()["cached"] is True
    assert response.json()["search_time_ms"] == 0.1


def test_last_page(client, services, search_response):
    discovery, _ = services

    discovery.search.return_value = search_response.model_copy(update={"start": 99})

    response = client.post(
        SEARCH_URL,
        json={"query": "transformer", "start": 99},
    )

    assert response.status_code == 200
    assert response.json()["has_more"] is False


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": ""},
        {"query": "   "},
        {"query": "x" * 501},
        {"query": "transformer", "start": -1},
        {"query": "transformer", "start": 1001},
        {"query": "transformer", "max_results": 0},
        {"query": "transformer", "max_results": 51},
        {"query": "transformer", "search_field": "invalid"},
        {"query": "transformer", "search_mode": "invalid"},
        {"query": "transformer", "sort_by": "invalid"},
        {"query": "transformer", "sort_order": "invalid"},
        {"query": "transformer", "categories": [""]},
        {"query": "transformer", "categories": ["cs.CL"] * 11},
    ],
)
def test_invalid_search_request(client, services, payload):
    discovery, _ = services

    response = client.post(SEARCH_URL, json=payload)

    assert response.status_code == 422

    discovery.search.assert_not_called()


@pytest.mark.parametrize(
    ("exception_type", "status_code"),
    [
        (ResearchQueryError, 422),
        (ArxivRateLimitError, 429),
        (ArxivUnavailableError, 503),
        (ArxivResponseError, 502),
        (ArxivResponseTooLargeError, 502),
        (ArxivParseError, 502),
        (ArxivClientError, 502),
    ],
)
def test_search_exception_mapping(
    client,
    services,
    exception_type,
    status_code,
):
    discovery, _ = services

    discovery.search.side_effect = exception_type(PRIVATE_ERROR)

    response = client.post(
        SEARCH_URL,
        json={"query": "transformer"},
    )

    assert response.status_code == status_code
    assert "detail" in response.json()
    assert PRIVATE_ERROR not in response.text


def test_successful_import(client, services):
    discovery, importer = services

    response = client.post(
        IMPORT_URL,
        json={"identifier": PAPER_ID},
    )

    assert response.status_code == 200

    body = response.json()

    assert body["arxiv_id"] == PAPER_ID
    assert body["content_sha256"] == DOCUMENT_ID
    assert body["size_bytes"] == 2215244

    document = body["document"]

    assert document["document_id"] == DOCUMENT_ID
    assert document["page_count"] == 15
    assert document["total_chunks"] == 66
    assert document["total_indexed"] == 66
    assert document["embedding_dimension"] == 384
    assert document["indexing_status"] == "indexed"
    assert document["duplicate"] is False

    importer.import_paper.assert_called_once_with(
        identifier=PAPER_ID,
        include_visuals=True,
        owner="api-fixture-user",
    )

    discovery.search.assert_not_called()


@pytest.mark.parametrize(
    "identifier",
    [
        PAPER_ID,
        f"arXiv:{PAPER_ID}",
        f"https://arxiv.org/abs/{PAPER_ID}",
        f"https://arxiv.org/pdf/{PAPER_ID}",
        f"https://arxiv.org/pdf/{PAPER_ID}.pdf",
    ],
)
def test_import_identifier_normalization(
    client,
    services,
    identifier,
):
    _, importer = services

    response = client.post(
        IMPORT_URL,
        json={"identifier": identifier},
    )

    assert response.status_code == 200

    importer.import_paper.assert_called_once_with(
        identifier=PAPER_ID,
        include_visuals=True,
        owner="api-fixture-user",
    )


def test_text_only_import(client, services):
    _, importer = services

    response = client.post(
        IMPORT_URL,
        json={
            "identifier": PAPER_ID,
            "include_visuals": False,
        },
    )

    assert response.status_code == 200

    importer.import_paper.assert_called_once_with(
        identifier=PAPER_ID,
        include_visuals=False,
        owner="api-fixture-user",
    )


def test_duplicate_import(client, services, import_response):
    _, importer = services

    document = import_response.document.model_copy(update={"duplicate": True})

    importer.import_paper.return_value = import_response.model_copy(
        update={"document": document}
    )

    response = client.post(
        IMPORT_URL,
        json={"identifier": PAPER_ID},
    )

    assert response.status_code == 200
    assert response.json()["document"]["duplicate"] is True


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"identifier": ""},
        {"identifier": "   "},
        {"identifier": "invalid"},
        {"identifier": "1706.03762v0"},
        {"identifier": "https://example.com/paper.pdf"},
        {"identifier": "https://arxiv.org.evil.com/pdf/1706.03762"},
        {"identifier": "file:///etc/passwd"},
        {"identifier": "../1706.03762"},
        {"identifier": "x" * 257},
        {"identifier": PAPER_ID, "include_visuals": "invalid"},
    ],
)
def test_invalid_import_request(client, services, payload):
    _, importer = services

    response = client.post(IMPORT_URL, json=payload)

    assert response.status_code == 422

    importer.import_paper.assert_not_called()


@pytest.mark.parametrize(
    ("exception_type", "status_code"),
    [
        (ArxivIdentifierError, 422),
        (PDFNotFoundError, 404),
        (PDFTooLargeError, 413),
        (PDFDownloadRateLimitError, 429),
        (PDFDownloadUnavailableError, 503),
        (PDFValidationError, 422),
        (DocumentValidationError, 422),
        (PDFParserError, 422),
        (NoIndexableTextError, 422),
        (PDFDownloadError, 502),
    ],
)
def test_import_exception_mapping(
    client,
    services,
    exception_type,
    status_code,
):
    _, importer = services

    importer.import_paper.side_effect = exception_type(PRIVATE_ERROR)

    response = client.post(
        IMPORT_URL,
        json={"identifier": PAPER_ID},
    )

    assert response.status_code == status_code
    assert "detail" in response.json()
    assert PRIVATE_ERROR not in response.text


def test_vector_database_failure(client, services):
    _, importer = services

    importer.import_paper.side_effect = ResponseHandlingException(
        RuntimeError(PRIVATE_ERROR)
    )

    response = client.post(
        IMPORT_URL,
        json={"identifier": PAPER_ID},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Vector database unavailable."
    assert PRIVATE_ERROR not in response.text


@pytest.mark.parametrize(
    ("endpoint", "payload", "service_index", "method"),
    [
        (
            SEARCH_URL,
            {"query": "transformer"},
            0,
            "search",
        ),
        (
            IMPORT_URL,
            {"identifier": PAPER_ID},
            1,
            "import_paper",
        ),
    ],
)
def test_unexpected_failure(
    client,
    services,
    endpoint,
    payload,
    service_index,
    method,
):
    service = services[service_index]

    getattr(service, method).side_effect = RuntimeError(PRIVATE_ERROR)

    response = client.post(endpoint, json=payload)

    assert response.status_code == 500
    assert PRIVATE_ERROR not in response.text


@pytest.mark.parametrize(
    "endpoint",
    [SEARCH_URL, IMPORT_URL],
)
def test_get_method_not_allowed(client, endpoint):
    response = client.get(endpoint)

    assert response.status_code == 405


@pytest.mark.parametrize(
    "endpoint",
    [SEARCH_URL, IMPORT_URL],
)
def test_malformed_json(client, endpoint):
    response = client.post(
        endpoint,
        content="{invalid json",
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422


def test_openapi_contract(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200

    schema = response.json()

    assert "post" in schema["paths"][SEARCH_URL]
    assert "post" in schema["paths"][IMPORT_URL]

    models = schema["components"]["schemas"]

    assert "ResearchSearchRequest" in models
    assert "ResearchSearchResponse" in models
    assert "ArxivImportRequest" in models
    assert "ArxivImportResponse" in models

    assert "has_more" in models["ResearchSearchResponse"]["properties"]


def test_unexpected_vector_database_response(client, services):
    from qdrant_client.http.exceptions import UnexpectedResponse

    _, importer = services

    importer.import_paper.side_effect = UnexpectedResponse(
        status_code=503,
        reason_phrase="Service Unavailable",
        content=PRIVATE_ERROR.encode(),
        headers={},
    )

    response = client.post(
        IMPORT_URL,
        json={"identifier": PAPER_ID},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Vector database unavailable."
    assert PRIVATE_ERROR not in response.text
