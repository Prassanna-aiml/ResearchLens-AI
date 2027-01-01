from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic, sleep
from unittest.mock import Mock

import pytest

from app.discovery.metadata_cache import (
    ResearchMetadataCache,
)
from app.discovery.query_builder import (
    ResearchQueryError,
)
from app.models.discovery import (
    ResearchSearchRequest,
    ResearchSearchResponse,
)
from app.services.discovery_service import (
    ResearchDiscoveryService,
)


def make_response(request):
    return ResearchSearchResponse(
        query=request.query,
        total_results=0,
        start=request.start,
        max_results=request.max_results,
        returned_results=0,
        papers=[],
        search_time_ms=100.0,
        cached=False,
    )


@pytest.fixture
def client():
    client = Mock()
    client.search.side_effect = make_response

    return client


@pytest.fixture
def service(client):
    return ResearchDiscoveryService(client=client)


@pytest.fixture
def request_data():
    return ResearchSearchRequest(query="efficient attention")


def test_cold_search(
    service,
    client,
    request_data,
):
    result = service.search(request_data)

    assert result.query == request_data.query
    assert result.cached is False
    assert result.search_time_ms >= 0

    client.search.assert_called_once_with(request_data)


def test_warm_search(
    service,
    client,
    request_data,
):
    first = service.search(request_data)
    second = service.search(request_data)

    assert first.cached is False
    assert second.cached is True

    assert client.search.call_count == 1
    assert service.cache.stats().hits == 1


def test_empty_results_are_cached(
    service,
    client,
    request_data,
):
    service.search(request_data)

    result = service.search(request_data)

    assert result.papers == []
    assert result.cached is True
    assert client.search.call_count == 1


def test_distinct_queries(service, client):
    service.search(ResearchSearchRequest(query="transformer"))

    service.search(ResearchSearchRequest(query="bert"))

    assert client.search.call_count == 2


def test_distinct_pagination(service, client):
    service.search(
        ResearchSearchRequest(
            query="attention",
            start=0,
        )
    )

    service.search(
        ResearchSearchRequest(
            query="attention",
            start=10,
        )
    )

    assert client.search.call_count == 2


def test_equivalent_queries_share_cache(
    service,
    client,
):
    first = ResearchSearchRequest(query="efficient attention")

    second = ResearchSearchRequest(query="efficient   attention")

    service.search(first)

    result = service.search(second)

    assert result.cached is True
    assert result.query == second.query
    assert client.search.call_count == 1


def test_response_isolation(
    service,
    request_data,
):
    first = service.search(request_data)

    first.query = "modified"

    second = service.search(request_data)

    assert second.query == request_data.query
    assert second is not first


def test_request_not_modified(
    service,
    request_data,
):
    before = request_data.model_dump()

    service.search(request_data)

    assert request_data.model_dump() == before


def test_invalid_query(
    service,
    client,
):
    request = ResearchSearchRequest(query="all:attention")

    with pytest.raises(ResearchQueryError):
        service.search(request)

    client.search.assert_not_called()


def test_failure_not_cached(
    service,
    client,
    request_data,
):
    client.search.side_effect = RuntimeError("Temporary failure")

    with pytest.raises(RuntimeError):
        service.search(request_data)

    assert service.cache.stats().size == 0
    assert service._inflight == {}

    client.search.side_effect = make_response

    result = service.search(request_data)

    assert result.cached is False
    assert client.search.call_count == 2


def test_expired_cache_refetched(client):
    now = [100.0]

    cache = ResearchMetadataCache(
        ttl_seconds=10,
        clock=lambda: now[0],
    )

    service = ResearchDiscoveryService(
        client=client,
        cache=cache,
    )

    request = ResearchSearchRequest(query="attention")

    service.search(request)

    now[0] += 10

    result = service.search(request)

    assert result.cached is False
    assert client.search.call_count == 2


def wait_for_misses(service, expected):
    deadline = monotonic() + 5

    while monotonic() < deadline:
        if service.cache.stats().misses >= expected:
            return

        sleep(0.005)

    pytest.fail("Concurrent callers did not reach cache lookup.")


def test_concurrent_identical_searches(
    service,
    client,
    request_data,
):
    started = Event()
    release = Event()

    def slow_search(request):
        started.set()

        assert release.wait(timeout=10)

        return make_response(request)

    client.search.side_effect = slow_search

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [
            executor.submit(
                service.search,
                request_data,
            )
            for _ in range(8)
        ]

        try:
            assert started.wait(timeout=5)

            wait_for_misses(service, 8)

            assert client.search.call_count == 1

        finally:
            release.set()

        results = [future.result(timeout=5) for future in futures]

    assert len(results) == 8

    assert all(result.cached is False for result in results)

    assert len({id(result) for result in results}) == 8

    assert client.search.call_count == 1
    assert service.cache.stats().size == 1
    assert service._inflight == {}


def test_concurrent_failure_propagation(
    service,
    client,
    request_data,
):
    started = Event()
    release = Event()

    def failing_search(request):
        started.set()

        assert release.wait(timeout=10)

        raise RuntimeError("arXiv unavailable")

    client.search.side_effect = failing_search

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [
            executor.submit(
                service.search,
                request_data,
            )
            for _ in range(4)
        ]

        try:
            assert started.wait(timeout=5)

            wait_for_misses(service, 4)

        finally:
            release.set()

        for future in futures:
            with pytest.raises(
                RuntimeError,
                match="arXiv unavailable",
            ):
                future.result(timeout=5)

    assert client.search.call_count == 1
    assert service.cache.stats().size == 0
    assert service._inflight == {}


def test_unrelated_queries_not_blocked(
    service,
    client,
):
    started = Event()
    release = Event()

    def search(request):
        if request.query == "slow query":
            started.set()

            assert release.wait(timeout=10)

        return make_response(request)

    client.search.side_effect = search

    with ThreadPoolExecutor(max_workers=2) as executor:
        slow_future = executor.submit(
            service.search,
            ResearchSearchRequest(query="slow query"),
        )

        try:
            assert started.wait(timeout=5)

            fast_future = executor.submit(
                service.search,
                ResearchSearchRequest(query="fast query"),
            )

            result = fast_future.result(timeout=5)

            assert result.query == "fast query"

        finally:
            release.set()

        assert slow_future.result(timeout=5).query == "slow query"

    assert client.search.call_count == 2


def test_default_client_lifecycle(
    monkeypatch,
    request_data,
):
    client = Mock()
    client.search.side_effect = make_response

    manager = Mock()
    manager.__enter__ = Mock(return_value=client)
    manager.__exit__ = Mock(return_value=False)

    factory = Mock(return_value=manager)

    monkeypatch.setattr(
        "app.services.discovery_service.ArxivClient",
        factory,
    )

    service = ResearchDiscoveryService()

    service.search(request_data)
    service.search(request_data)

    factory.assert_called_once()

    manager.__enter__.assert_called_once()
    manager.__exit__.assert_called_once()

    assert client.search.call_count == 1
