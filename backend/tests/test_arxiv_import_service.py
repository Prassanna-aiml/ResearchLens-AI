from hashlib import sha256
from unittest.mock import MagicMock, Mock

import pymupdf
import pytest

from app.discovery.downloaded_pdf import DownloadedPDF
from app.discovery.pdf_downloader import (
    PDFDownloadUnavailableError,
)
from app.services import arxiv_import_service
from app.services.arxiv_import_service import ArxivImportService
from app.services.document_service import DocumentService
from app.services.ingestion_service import (
    DocumentIngestionService,
)


@pytest.fixture
def downloaded_pdf():
    with pymupdf.open() as document:
        page = document.new_page()

        page.insert_text(
            (72, 72),
            "ResearchLens AI arXiv import test.",
        )

        content = document.tobytes()

    return DownloadedPDF(
        arxiv_id="1706.03762v7",
        filename="1706.03762v7.pdf",
        source_url="https://arxiv.org/pdf/1706.03762v7",
        content=content,
        size_bytes=len(content),
        content_sha256=sha256(content).hexdigest(),
        page_count=1,
        download_time_ms=25.0,
    )


@pytest.fixture
def document_response(tmp_path, downloaded_pdf):
    embedding_service = Mock()

    embedding_service.embed_document.return_value = Mock(
        embeddings=[Mock()],
        total_embeddings=1,
        embedding_dimension=384,
        model_name="test-model",
    )

    vector_store = Mock()

    vector_store.index_document.return_value = Mock(
        total_indexed=1,
        collection_name="test_documents",
        status="indexed",
    )

    service = DocumentIngestionService(
        document_service=DocumentService(
            upload_dir=tmp_path / "uploads",
        ),
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    return service.ingest(
        filename=downloaded_pdf.filename,
        file_bytes=downloaded_pdf.content,
        include_visuals=False,
    )


@pytest.fixture
def dependencies(downloaded_pdf, document_response):
    downloader = MagicMock()

    downloader.__enter__.return_value = downloader
    downloader.__exit__.return_value = False
    downloader.download.return_value = downloaded_pdf

    factory = Mock(return_value=downloader)

    ingestion = Mock()
    ingestion.ingest.return_value = document_response

    return factory, downloader, ingestion


@pytest.fixture
def service(dependencies):
    factory, _, ingestion = dependencies

    return ArxivImportService(
        ingestion_service=ingestion,
        downloader_factory=factory,
    )


def test_successful_import(
    service,
    downloaded_pdf,
    document_response,
):
    result = service.import_paper("1706.03762v7")

    assert result.arxiv_id == downloaded_pdf.arxiv_id
    assert result.source_url == downloaded_pdf.source_url

    assert result.content_sha256 == downloaded_pdf.content_sha256

    assert result.size_bytes == downloaded_pdf.size_bytes
    assert result.download_time_ms == 25.0
    assert result.document == document_response

    assert result.ingestion_time_ms >= 0
    assert result.total_time_ms >= result.ingestion_time_ms


def test_identifier_forwarded(service, dependencies):
    _, downloader, _ = dependencies

    identifier = "https://arxiv.org/abs/1706.03762v7"

    service.import_paper(identifier)

    downloader.download.assert_called_once_with(
        identifier,
    )


@pytest.mark.parametrize("include_visuals", [True, False])
def test_ingestion_receives_downloaded_bytes(
    service,
    dependencies,
    downloaded_pdf,
    include_visuals,
):
    _, _, ingestion = dependencies

    service.import_paper(
        "1706.03762v7",
        include_visuals=include_visuals,
    )

    ingestion.ingest.assert_called_once_with(
        filename=downloaded_pdf.filename,
        file_bytes=downloaded_pdf.content,
        include_visuals=include_visuals,
    )


def test_visuals_enabled_by_default(
    service,
    dependencies,
):
    _, _, ingestion = dependencies

    service.import_paper("1706.03762v7")

    assert ingestion.ingest.call_args.kwargs["include_visuals"] is True


def test_downloader_context_lifecycle(
    service,
    dependencies,
):
    factory, downloader, _ = dependencies

    service.import_paper("1706.03762v7")

    factory.assert_called_once_with()
    downloader.__enter__.assert_called_once_with()
    downloader.__exit__.assert_called_once_with(
        None,
        None,
        None,
    )


def test_downloader_closed_before_ingestion(
    service,
    dependencies,
    document_response,
):
    _, downloader, ingestion = dependencies

    def ingest(**kwargs):
        downloader.__exit__.assert_called_once()

        return document_response

    ingestion.ingest.side_effect = ingest

    service.import_paper("1706.03762v7")


def test_download_failure_prevents_ingestion(
    service,
    dependencies,
):
    _, downloader, ingestion = dependencies

    downloader.download.side_effect = PDFDownloadUnavailableError(
        "Download unavailable."
    )

    with pytest.raises(PDFDownloadUnavailableError):
        service.import_paper("1706.03762v7")

    ingestion.ingest.assert_not_called()
    downloader.__exit__.assert_called_once()


def test_ingestion_failure_propagates(
    service,
    dependencies,
):
    _, downloader, ingestion = dependencies

    ingestion.ingest.side_effect = RuntimeError("Ingestion failed.")

    with pytest.raises(RuntimeError, match="Ingestion failed"):
        service.import_paper("1706.03762v7")

    downloader.__exit__.assert_called_once()


def test_document_identity_mismatch(
    service,
    dependencies,
    document_response,
):
    _, _, ingestion = dependencies

    ingestion.ingest.return_value = document_response.model_copy(
        update={"document_id": "f" * 64}
    )

    with pytest.raises(
        RuntimeError,
        match="Imported document identity mismatch",
    ):
        service.import_paper("1706.03762v7")


def test_duplicate_status_preserved(
    service,
    dependencies,
    document_response,
):
    _, _, ingestion = dependencies

    ingestion.ingest.return_value = document_response.model_copy(
        update={"duplicate": True}
    )

    result = service.import_paper("1706.03762v7")

    assert result.document.duplicate is True


def test_default_ingestion_provider(
    dependencies,
    monkeypatch,
):
    factory, _, ingestion = dependencies

    provider = Mock(return_value=ingestion)

    monkeypatch.setattr(
        arxiv_import_service,
        "get_document_ingestion_service",
        provider,
    )

    service = ArxivImportService(
        downloader_factory=factory,
    )

    service.import_paper("1706.03762v7")

    provider.assert_called_once_with()
    ingestion.ingest.assert_called_once()
