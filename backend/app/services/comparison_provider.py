from threading import Lock

from app.services.comparison_service import ComparisonService


class ComparisonServiceProvider:
    """Thread-safe, lazy comparison service provider."""

    def __init__(self):
        self._service: ComparisonService | None = None
        self._lock = Lock()

    def get(self) -> ComparisonService:
        with self._lock:
            if self._service is None:
                self._service = ComparisonService()

            return self._service


comparison_service_provider = ComparisonServiceProvider()


def get_comparison_service() -> ComparisonService:
    return comparison_service_provider.get()
