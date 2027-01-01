from collections.abc import Callable
from time import perf_counter

from app.discovery.pdf_downloader import ArxivPDFDownloader
from app.models.arxiv_import import ArxivImportResponse
from app.services.ingestion_provider import (
    get_document_ingestion_service,
)
from app.services.ingestion_service import (
    DocumentIngestionService,
)


class ArxivImportService:
    """Import arXiv PDFs through shared document ingestion."""

    def __init__(
        self,
        ingestion_service: DocumentIngestionService | None = None,
        downloader_factory: Callable[[], ArxivPDFDownloader] | None = None,
    ):
        self._ingestion_service = ingestion_service

        self._downloader_factory = (
            downloader_factory if downloader_factory is not None else ArxivPDFDownloader
        )

    def import_paper(
        self,
        identifier: str,
        include_visuals: bool = True,
    ) -> ArxivImportResponse:
        started_at = perf_counter()

        with self._downloader_factory() as downloader:
            downloaded = downloader.download(identifier)

        ingestion_service = (
            self._ingestion_service
            if self._ingestion_service is not None
            else get_document_ingestion_service()
        )

        ingestion_started_at = perf_counter()

        document = ingestion_service.ingest(
            filename=downloaded.filename,
            file_bytes=downloaded.content,
            include_visuals=include_visuals,
        )

        ingestion_time_ms = (perf_counter() - ingestion_started_at) * 1000

        if document.document_id != downloaded.content_sha256:
            raise RuntimeError("Imported document identity mismatch.")

        return ArxivImportResponse(
            arxiv_id=downloaded.arxiv_id,
            source_url=str(downloaded.source_url),
            content_sha256=downloaded.content_sha256,
            size_bytes=downloaded.size_bytes,
            download_time_ms=downloaded.download_time_ms,
            ingestion_time_ms=ingestion_time_ms,
            total_time_ms=(perf_counter() - started_at) * 1000,
            document=document,
        )
