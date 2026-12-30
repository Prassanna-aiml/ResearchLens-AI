from threading import Lock

from app.services.rag_service import RAGService


class RAGServiceProvider:
    """Manage one reusable RAG service per application process."""

    def __init__(self):
        self._service: RAGService | None = None
        self._lock = Lock()

    def get_service(self) -> RAGService:
        with self._lock:
            if self._service is None:
                self._service = RAGService()

            return self._service


rag_service_provider = RAGServiceProvider()


def get_rag_service() -> RAGService:
    return rag_service_provider.get_service()
