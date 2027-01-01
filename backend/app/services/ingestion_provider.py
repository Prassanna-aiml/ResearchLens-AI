from threading import Lock

from app.services.ingestion_service import (
    DocumentIngestionService,
)


class DocumentIngestionServiceProvider:
    """Provide a reusable ingestion service per process."""

    def __init__(self):
        self._service: DocumentIngestionService | None = None
        self._lock = Lock()

    def get_service(self) -> DocumentIngestionService:
        with self._lock:
            if self._service is None:
                self._service = DocumentIngestionService()

            return self._service


document_ingestion_service_provider = DocumentIngestionServiceProvider()


def get_document_ingestion_service() -> DocumentIngestionService:
    return document_ingestion_service_provider.get_service()
