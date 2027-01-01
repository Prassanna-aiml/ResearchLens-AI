from hashlib import sha256
from unittest.mock import Mock

import pymupdf
import pytest

from app.models.visual_ingestion import VisualIngestionResult
from app.services.document_service import (
    DocumentService,
    DocumentValidationError,
)
from app.services.ingestion_service import (
    DocumentIngestionService,
    NoIndexableTextError,
)


@pytest.fixture
def sample_pdf():
    with pymupdf.open() as document:
        page = document.new_page()

        page.insert_text(
            (72, 72),
            "ResearchLens AI shared ingestion test.",
        )

        return document.tobytes()


@pytest.fixture
def dependencies(tmp_path):
    document_service = DocumentService(
        upload_dir=tmp_path / "uploads",
    )

    embedding_service = Mock()

    embedding_service.embed_document.return_value = Mock(
        embeddings=[Mock()],
        total_embeddings=1,
        embedding_dimension=384,
        model_name="test-embedding-model",
    )

    vector_store = Mock()

    vector_store.index_document.return_value = Mock(
        total_indexed=1,
        collection_name="test_documents",
        status="indexed",
    )

    visual_service = Mock()

    visual_service.index_document.return_value = VisualIngestionResult(
        status="no_visuals",
        collection_name="test_visuals",
        embedding_dimension=384,
    )

    return {
        "document_service": document_service,
        "embedding_service": embedding_service,
        "vector_store": vector_store,
        "visual_service": visual_service,
    }


@pytest.fixture
def service(dependencies):
    return DocumentIngestionService(**dependencies)


def test_successful_ingestion(service, sample_pdf):
    result = service.ingest(
        filename="research.pdf",
        file_bytes=sample_pdf,
    )

    assert result.document_id == sha256(sample_pdf).hexdigest()
    assert result.filename == "research.pdf"
    assert result.page_count == 1
    assert result.duplicate is False
    assert result.total_words > 0
    assert result.total_chunks == 1
    assert result.total_embeddings == 1
    assert result.embedding_dimension == 384
    assert result.total_indexed == 1
    assert result.indexing_status == "indexed"
    assert result.collection_name == "test_documents"
    assert result.visual_ingestion.status == "no_visuals"


def test_duplicate_content_identity(service, sample_pdf):
    first = service.ingest(
        filename="manual.pdf",
        file_bytes=sample_pdf,
    )

    second = service.ingest(
        filename="arxiv.pdf",
        file_bytes=sample_pdf,
    )

    assert first.document_id == second.document_id
    assert first.duplicate is False
    assert second.duplicate is True


def test_duplicate_reindexes(
    service,
    sample_pdf,
    dependencies,
):
    for filename in ("first.pdf", "second.pdf"):
        service.ingest(
            filename=filename,
            file_bytes=sample_pdf,
        )

    assert dependencies["vector_store"].index_document.call_count == 2

    assert dependencies["visual_service"].index_document.call_count == 2


def test_text_only_ingestion(
    service,
    sample_pdf,
    dependencies,
):
    result = service.ingest(
        filename="research.pdf",
        file_bytes=sample_pdf,
        include_visuals=False,
    )

    assert result.indexing_status == "indexed"
    assert result.visual_ingestion.status == "not_requested"

    dependencies["visual_service"].index_document.assert_not_called()


def test_visual_service_receives_original_bytes(
    service,
    sample_pdf,
    dependencies,
):
    result = service.ingest(
        filename="research.pdf",
        file_bytes=sample_pdf,
    )

    args = dependencies["visual_service"].index_document.call_args.args

    file_bytes, parsed_document = args

    assert file_bytes == sample_pdf
    assert parsed_document.document_id == result.document_id


def test_request_specific_visual_override(
    service,
    sample_pdf,
    dependencies,
):
    override = Mock()

    override.index_document.return_value = VisualIngestionResult(
        status="no_visuals",
        collection_name="override_visuals",
        embedding_dimension=384,
    )

    result = service.ingest(
        filename="research.pdf",
        file_bytes=sample_pdf,
        visual_service_override=override,
    )

    assert result.visual_ingestion.collection_name == "override_visuals"

    override.index_document.assert_called_once()

    dependencies["visual_service"].index_document.assert_not_called()


def test_visual_override_does_not_mutate_service(
    service,
    sample_pdf,
    dependencies,
):
    override = Mock()

    override.index_document.return_value = VisualIngestionResult(
        status="no_visuals",
        collection_name="override_visuals",
        embedding_dimension=384,
    )

    service.ingest(
        filename="research.pdf",
        file_bytes=sample_pdf,
        visual_service_override=override,
    )

    result = service.ingest(
        filename="research.pdf",
        file_bytes=sample_pdf,
    )

    assert result.visual_ingestion.collection_name == "test_visuals"

    override.index_document.assert_called_once()

    dependencies["visual_service"].index_document.assert_called_once()


def test_disabled_visuals_ignores_override(
    service,
    sample_pdf,
):
    override = Mock()

    result = service.ingest(
        filename="research.pdf",
        file_bytes=sample_pdf,
        include_visuals=False,
        visual_service_override=override,
    )

    assert result.visual_ingestion.status == "not_requested"

    override.index_document.assert_not_called()


@pytest.mark.parametrize(
    "stage",
    [
        "extraction",
        "representation",
        "embedding",
        "indexing",
    ],
)
def test_visual_failure_preserves_text(
    service,
    sample_pdf,
    dependencies,
    stage,
):
    dependencies["visual_service"].index_document.return_value = VisualIngestionResult(
        status="failed",
        failed_stage=stage,
        error_message="Simulated visual failure.",
    )

    result = service.ingest(
        filename="research.pdf",
        file_bytes=sample_pdf,
    )

    assert result.indexing_status == "indexed"
    assert result.total_indexed == 1
    assert result.visual_ingestion.status == "failed"
    assert result.visual_ingestion.failed_stage == stage
    assert "visual processing failed" in result.message


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("invalid.txt", b"Not a PDF"),
        ("empty.pdf", b""),
        ("invalid.pdf", b"Invalid PDF content"),
    ],
)
def test_invalid_document_stops_pipeline(
    service,
    dependencies,
    filename,
    content,
):
    with pytest.raises(DocumentValidationError):
        service.ingest(
            filename=filename,
            file_bytes=content,
        )

    dependencies["embedding_service"].embed_document.assert_not_called()

    dependencies["vector_store"].index_document.assert_not_called()

    dependencies["visual_service"].index_document.assert_not_called()


def test_no_embeddings_stops_pipeline(
    service,
    sample_pdf,
    dependencies,
):
    dependencies["embedding_service"].embed_document.return_value = Mock(
        embeddings=[],
        total_embeddings=0,
    )

    with pytest.raises(NoIndexableTextError):
        service.ingest(
            filename="research.pdf",
            file_bytes=sample_pdf,
        )

    dependencies["vector_store"].index_document.assert_not_called()

    dependencies["visual_service"].index_document.assert_not_called()


def test_embedding_failure_stops_pipeline(
    service,
    sample_pdf,
    dependencies,
):
    dependencies["embedding_service"].embed_document.side_effect = RuntimeError(
        "Embedding failed."
    )

    with pytest.raises(RuntimeError, match="Embedding failed"):
        service.ingest(
            filename="research.pdf",
            file_bytes=sample_pdf,
        )

    dependencies["vector_store"].index_document.assert_not_called()

    dependencies["visual_service"].index_document.assert_not_called()


def test_text_indexing_failure_stops_visuals(
    service,
    sample_pdf,
    dependencies,
):
    dependencies["vector_store"].index_document.side_effect = RuntimeError(
        "Indexing failed."
    )

    with pytest.raises(RuntimeError, match="Indexing failed"):
        service.ingest(
            filename="research.pdf",
            file_bytes=sample_pdf,
        )

    dependencies["visual_service"].index_document.assert_not_called()


def test_pipeline_execution_order(
    service,
    sample_pdf,
    dependencies,
):
    tracker = Mock()

    tracker.attach_mock(
        dependencies["embedding_service"].embed_document,
        "embed",
    )

    tracker.attach_mock(
        dependencies["vector_store"].index_document,
        "index",
    )

    tracker.attach_mock(
        dependencies["visual_service"].index_document,
        "visuals",
    )

    service.ingest(
        filename="research.pdf",
        file_bytes=sample_pdf,
    )

    operations = [call[0] for call in tracker.mock_calls]

    assert operations == [
        "embed",
        "index",
        "visuals",
    ]
