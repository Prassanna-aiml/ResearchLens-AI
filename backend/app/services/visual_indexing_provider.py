from threading import Lock

from app.services.visual_indexing_service import (
    VisualIndexingService,
)


class VisualIndexingServiceProvider:
    def __init__(self):
        self._service: VisualIndexingService | None = None
        self._lock = Lock()

    def get_service(self) -> VisualIndexingService:
        with self._lock:
            if self._service is None:
                self._service = VisualIndexingService()

            return self._service


visual_indexing_service_provider = (
    VisualIndexingServiceProvider()
)


def get_visual_indexing_service() -> VisualIndexingService:
    return visual_indexing_service_provider.get_service()
