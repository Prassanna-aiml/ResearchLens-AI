from threading import Lock

from app.services.multimodal_rag_service import MultimodalRAGService


class MultimodalRAGServiceProvider:
    """Manage one reusable multimodal RAG service per process."""

    def __init__(self):
        self._service: MultimodalRAGService | None = None
        self._lock = Lock()

    def get_service(self) -> MultimodalRAGService:
        with self._lock:
            if self._service is None:
                self._service = MultimodalRAGService()

            return self._service


multimodal_rag_service_provider = MultimodalRAGServiceProvider()


def get_multimodal_rag_service() -> MultimodalRAGService:
    return multimodal_rag_service_provider.get_service()
