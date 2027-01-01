from threading import Lock

from app.services.discovery_service import (
    ResearchDiscoveryService,
)


class ResearchDiscoveryServiceProvider:
    """Lazily initialize one discovery service per process."""

    def __init__(self):
        self._service: ResearchDiscoveryService | None = None

        self._lock = Lock()

    def get_service(self) -> ResearchDiscoveryService:
        with self._lock:
            if self._service is None:
                self._service = ResearchDiscoveryService()

            return self._service


research_discovery_service_provider = ResearchDiscoveryServiceProvider()


def get_research_discovery_service() -> ResearchDiscoveryService:
    return research_discovery_service_provider.get_service()
