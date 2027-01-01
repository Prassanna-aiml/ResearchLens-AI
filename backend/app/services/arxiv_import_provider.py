from threading import Lock

from app.services.arxiv_import_service import ArxivImportService


class ArxivImportServiceProvider:
    """Lazily initialize one import service per process."""

    def __init__(self):
        self._service: ArxivImportService | None = None
        self._lock = Lock()

    def get_service(self) -> ArxivImportService:
        with self._lock:
            if self._service is None:
                self._service = ArxivImportService()

            return self._service


arxiv_import_service_provider = ArxivImportServiceProvider()


def get_arxiv_import_service() -> ArxivImportService:
    return arxiv_import_service_provider.get_service()
