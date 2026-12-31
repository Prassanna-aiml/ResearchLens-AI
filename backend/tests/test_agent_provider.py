from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from app.services.agent_provider import (
    ResearchAgentServiceProvider,
    get_research_agent_service,
)
from app.services.agent_service import ResearchAgentService


def test_provider_is_lazy():
    provider = ResearchAgentServiceProvider()

    assert provider._service is None


def test_provider_returns_service():
    provider = ResearchAgentServiceProvider()

    assert isinstance(
        provider.get_service(),
        ResearchAgentService,
    )


def test_provider_reuses_service():
    provider = ResearchAgentServiceProvider()

    assert provider.get_service() is provider.get_service()


def test_provider_reuses_compiled_graph():
    provider = ResearchAgentServiceProvider()

    assert (
        provider.get_service().graph
        is provider.get_service().graph
    )


def test_concurrent_initialization():
    provider = ResearchAgentServiceProvider()

    with ThreadPoolExecutor(max_workers=8) as pool:
        services = list(
            pool.map(
                lambda _: provider.get_service(),
                range(100),
            )
        )

    assert len({id(service) for service in services}) == 1
    assert len({id(service.graph) for service in services}) == 1


def test_failed_initialization_can_retry():
    provider = ResearchAgentServiceProvider()

    with patch(
        "app.services.agent_provider.ResearchAgentService",
        side_effect=RuntimeError("Initialization failed"),
    ), pytest.raises(RuntimeError):
        provider.get_service()

    assert provider._service is None

    assert isinstance(
        provider.get_service(),
        ResearchAgentService,
    )


def test_dependency_reuses_service():
    assert (
        get_research_agent_service()
        is get_research_agent_service()
    )
