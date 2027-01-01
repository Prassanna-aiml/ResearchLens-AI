from concurrent.futures import ThreadPoolExecutor

from app.services.discovery_provider import (
    ResearchDiscoveryServiceProvider,
    get_research_discovery_service,
)
from app.services.discovery_service import (
    ResearchDiscoveryService,
)


def test_lazy_initialization():
    provider = ResearchDiscoveryServiceProvider()

    assert provider._service is None

    service = provider.get_service()

    assert isinstance(
        service,
        ResearchDiscoveryService,
    )


def test_same_service_reused():
    provider = ResearchDiscoveryServiceProvider()

    first = provider.get_service()
    second = provider.get_service()

    assert first is second
    assert first.cache is second.cache


def test_independent_providers():
    first = ResearchDiscoveryServiceProvider()
    second = ResearchDiscoveryServiceProvider()

    assert first.get_service() is not second.get_service()


def test_concurrent_initialization():
    provider = ResearchDiscoveryServiceProvider()

    with ThreadPoolExecutor(max_workers=8) as executor:
        services = list(
            executor.map(
                lambda _: provider.get_service(),
                range(100),
            )
        )

    assert len({id(service) for service in services}) == 1


def test_global_dependency():
    assert get_research_discovery_service() is get_research_discovery_service()
