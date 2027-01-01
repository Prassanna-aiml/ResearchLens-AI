from unittest.mock import Mock

import pymupdf
import pytest
from qdrant_client import QdrantClient

from app.main import app
from app.models.visual_ingestion import VisualIngestionResult
from app.retrieval.vector_store import VectorStore
from app.services.document_service import DocumentService
from app.services.ingestion_provider import get_document_ingestion_service
from app.services.ingestion_service import DocumentIngestionService
from app.services.visual_indexing_provider import get_visual_indexing_service
from tests.workspace_client import WorkspaceClient

pytestmark = pytest.mark.usefixtures("signed_in_fixture")

client = WorkspaceClient(app)


@pytest.fixture
def isolated_document_storage(tmp_path):
    return DocumentService(
        upload_dir=tmp_path / "uploads",
    )


@pytest.fixture
def sample_pdf():
    with pymupdf.open() as document:
        page = document.new_page()

        page.insert_text(
            (72, 72),
            "ResearchLens AI sample research paper.",
        )

        return document.tobytes()


@pytest.fixture
def isolated_vector_storage():
    qdrant_client = QdrantClient(":memory:")

    store = VectorStore(
        client=qdrant_client,
        collection_name="test_documents",
    )

    try:
        yield store
    finally:
        qdrant_client.close()


@pytest.fixture(autouse=True)
def isolated_ingestion_service(
    isolated_document_storage,
    isolated_vector_storage,
    monkeypatch,
):
    service = DocumentIngestionService(
        document_service=isolated_document_storage,
        vector_store=isolated_vector_storage,
    )

    monkeypatch.setitem(
        app.dependency_overrides,
        get_document_ingestion_service,
        lambda: service,
    )

    return service


def test_pdf_upload(sample_pdf):
    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "research.pdf",
                sample_pdf,
                "application/pdf",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["page_count"] == 1
    assert data["total_words"] > 0
    assert len(data["document_id"]) == 64
    assert data["duplicate"] is False
    assert data["total_chunks"] > 0
    assert data["total_embeddings"] == data["total_chunks"]
    assert data["embedding_dimension"] == 384
    assert data["total_indexed"] == data["total_embeddings"]
    assert data["indexing_status"] == "indexed"
    assert data["collection_name"] == "test_documents"


def test_duplicate_pdf(sample_pdf):
    first = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "first.pdf",
                sample_pdf,
                "application/pdf",
            )
        },
    )

    second = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "second.pdf",
                sample_pdf,
                "application/pdf",
            )
        },
    )

    assert first.status_code == 200
    assert second.status_code == 200

    assert first.json()["document_id"] == second.json()["document_id"]

    assert second.json()["duplicate"] is True


def test_invalid_file_type():
    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "sample.txt",
                b"Not a PDF",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400


def test_corrupted_pdf():
    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "broken.pdf",
                b"Invalid PDF content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400


def test_empty_pdf():
    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "empty.pdf",
                b"",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400


@pytest.fixture(autouse=True)
def isolated_visual_indexing():
    service = Mock()

    service.index_document.return_value = VisualIngestionResult(
        status="no_visuals",
        collection_name="test_visuals",
        embedding_dimension=384,
    )

    app.dependency_overrides[get_visual_indexing_service] = lambda: service

    try:
        yield service
    finally:
        app.dependency_overrides.pop(
            get_visual_indexing_service,
            None,
        )


def upload_sample(sample_pdf, params=None):
    return client.post(
        "/api/v1/documents/upload",
        params=params,
        files={
            "file": (
                "research.pdf",
                sample_pdf,
                "application/pdf",
            )
        },
    )


def test_visual_ingestion_enabled_by_default(
    sample_pdf,
    isolated_visual_indexing,
):
    response = upload_sample(sample_pdf)

    assert response.status_code == 200

    data = response.json()

    assert data["visual_ingestion"]["status"] == "no_visuals"

    isolated_visual_indexing.index_document.assert_called_once()


def test_visual_ingestion_explicitly_enabled(
    sample_pdf,
    isolated_visual_indexing,
):
    response = upload_sample(
        sample_pdf,
        params={"include_visuals": "true"},
    )

    assert response.status_code == 200

    isolated_visual_indexing.index_document.assert_called_once()


def test_text_only_upload(
    sample_pdf,
    isolated_visual_indexing,
):
    response = upload_sample(
        sample_pdf,
        params={"include_visuals": "false"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["indexing_status"] == "indexed"

    assert data["visual_ingestion"]["status"] == "not_requested"

    isolated_visual_indexing.index_document.assert_not_called()


def test_visual_ingestion_receives_original_pdf(
    sample_pdf,
    isolated_visual_indexing,
):
    response = upload_sample(sample_pdf)

    assert response.status_code == 200

    args = isolated_visual_indexing.index_document.call_args.args

    file_bytes, parsed_document = args

    assert file_bytes == sample_pdf

    assert parsed_document.document_id == response.json()["document_id"]

    assert parsed_document.filename == "research.pdf"


def test_successful_visual_ingestion_response(
    sample_pdf,
    isolated_visual_indexing,
):
    isolated_visual_indexing.index_document.return_value = VisualIngestionResult(
        status="indexed",
        total_assets=9,
        total_figures=5,
        total_tables=4,
        total_image_bytes=767517,
        total_representations=15,
        total_embeddings=15,
        total_indexed=15,
        collection_name="test_visuals",
        embedding_dimension=384,
    )

    response = upload_sample(sample_pdf)

    assert response.status_code == 200

    data = response.json()
    visual = data["visual_ingestion"]

    assert data["indexing_status"] == "indexed"

    assert visual["status"] == "indexed"
    assert visual["total_assets"] == 9
    assert visual["total_figures"] == 5
    assert visual["total_tables"] == 4
    assert visual["total_indexed"] == 15

    assert data["collection_name"] == "test_documents"
    assert visual["collection_name"] == "test_visuals"


@pytest.mark.parametrize(
    "stage",
    [
        "extraction",
        "representation",
        "embedding",
        "indexing",
    ],
)
def test_visual_failure_preserves_text_ingestion(
    sample_pdf,
    isolated_visual_indexing,
    stage,
):
    isolated_visual_indexing.index_document.return_value = VisualIngestionResult(
        status="failed",
        failed_stage=stage,
        error_message="Scientific visual processing failed.",
    )

    response = upload_sample(sample_pdf)

    assert response.status_code == 200

    data = response.json()

    assert data["indexing_status"] == "indexed"
    assert data["total_indexed"] > 0

    visual = data["visual_ingestion"]

    assert visual["status"] == "failed"
    assert visual["failed_stage"] == stage

    assert "visual processing failed" in data["message"]


def test_invalid_pdf_does_not_index_visuals(
    isolated_visual_indexing,
):
    response = upload_sample(b"Invalid PDF")

    assert response.status_code == 400

    isolated_visual_indexing.index_document.assert_not_called()


def test_invalid_include_visuals_parameter(
    sample_pdf,
    isolated_visual_indexing,
):
    response = upload_sample(
        sample_pdf,
        params={"include_visuals": "invalid"},
    )

    assert response.status_code == 422

    isolated_visual_indexing.index_document.assert_not_called()


def test_duplicate_upload_retries_visual_ingestion(
    sample_pdf,
    isolated_visual_indexing,
):
    isolated_visual_indexing.index_document.side_effect = [
        VisualIngestionResult(
            status="failed",
            failed_stage="indexing",
            error_message="Temporary failure.",
        ),
        VisualIngestionResult(
            status="no_visuals",
            collection_name="test_visuals",
            embedding_dimension=384,
        ),
    ]

    first = upload_sample(sample_pdf)
    second = upload_sample(sample_pdf)

    assert first.status_code == 200
    assert second.status_code == 200

    assert first.json()["visual_ingestion"]["status"] == "failed"

    assert second.json()["visual_ingestion"]["status"] == "no_visuals"

    assert second.json()["duplicate"] is True

    assert first.json()["document_id"] == second.json()["document_id"]

    assert isolated_visual_indexing.index_document.call_count == 2


def test_text_indexing_failure_prevents_visual_ingestion(
    sample_pdf,
    isolated_visual_indexing,
    isolated_document_storage,
    monkeypatch,
):
    store = Mock()

    store.index_document.side_effect = RuntimeError("Simulated text indexing failure")

    failing_service = DocumentIngestionService(
        document_service=isolated_document_storage,
        vector_store=store,
    )

    monkeypatch.setitem(
        app.dependency_overrides,
        get_document_ingestion_service,
        lambda: failing_service,
    )

    with WorkspaceClient(
        app,
        raise_server_exceptions=False,
    ) as error_client:
        response = error_client.post(
            "/api/v1/documents/upload",
            files={
                "file": (
                    "research.pdf",
                    sample_pdf,
                    "application/pdf",
                )
            },
        )

    assert response.status_code == 500

    isolated_visual_indexing.index_document.assert_not_called()


def test_upload_openapi_visual_parameter():
    schema = app.openapi()

    operation = schema["paths"]["/api/v1/documents/upload"]["post"]

    parameter = next(
        item for item in operation["parameters"] if item["name"] == "include_visuals"
    )

    assert parameter["in"] == "query"
    assert parameter["required"] is False
    assert parameter["schema"]["default"] is True

    response_schema = schema["components"]["schemas"]["DocumentUploadResponse"]

    assert "visual_ingestion" in response_schema["properties"]
