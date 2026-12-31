from threading import Lock

from app.services.agent_service import ResearchAgentService


class ResearchAgentServiceProvider:
    """Manage one reusable research agent service per process."""

    def __init__(self):
        self._service: ResearchAgentService | None = None
        self._lock = Lock()

    def get_service(self) -> ResearchAgentService:

        with self._lock:

            if self._service is None:
                self._service = ResearchAgentService()

            return self._service


research_agent_service_provider = (
    ResearchAgentServiceProvider()
)


def get_research_agent_service() -> ResearchAgentService:
    return research_agent_service_provider.get_service()
