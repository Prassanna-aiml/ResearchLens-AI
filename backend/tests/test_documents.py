import pymupdf
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.api.routes import documents
from app.main import app
from app.retrieval.vector_store import VectorStore
from app.services.document_service import DocumentService

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_document_storage(tmp_path, monkeypatch):
    service = DocumentService(
        upload_dir=tmp_path / "uploads",
    )

    monkeypatch.setattr(
        documents,
        "document_service",
        service,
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


@pytest.fixture(autouse=True)
def isolated_vector_storage(monkeypatch):
    client = QdrantClient(":memory:")

    store = VectorStore(
        client=client,
        collection_name="test_documents",
    )

    monkeypatch.setattr(
        documents,
        "VectorStore",
        lambda: store,
    )

    yield

    client.close()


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
