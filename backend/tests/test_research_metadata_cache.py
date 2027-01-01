from concurrent.futures import ThreadPoolExecutor

import pytest

from app.discovery.metadata_cache import ResearchMetadataCache
from app.models.discovery import ResearchSearchResponse


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def cache(clock):
    return ResearchMetadataCache(
        max_entries=3,
        ttl_seconds=10.0,
        clock=clock,
    )


def make_response(query="attention"):
    return ResearchSearchResponse(
        query=query,
        total_results=0,
        start=0,
        max_results=10,
        returned_results=0,
        papers=[],
        search_time_ms=100.0,
        cached=False,
    )


def test_initial_stats(cache):
    stats = cache.stats()

    assert stats.size == 0
    assert stats.capacity == 3
    assert stats.hits == 0
    assert stats.misses == 0
    assert stats.evictions == 0
    assert stats.expirations == 0
    assert stats.hit_rate == 0.0


def test_cache_miss(cache):
    assert cache.get("missing") is None
    assert cache.stats().misses == 1


def test_insert_and_retrieve(cache):
    response = make_response()

    cache.put("a", response)

    result = cache.get("a")

    assert result == response
    assert result is not response
    assert cache.stats().hits == 1


def test_successful_empty_results_cached(cache):
    cache.put("a", make_response())

    result = cache.get("a")

    assert result is not None
    assert result.papers == []
    assert result.total_results == 0


def test_unexpired_entry(cache, clock):
    cache.put("a", make_response())

    clock.advance(9.9)

    assert cache.get("a") is not None


def test_exact_expiration_boundary(cache, clock):
    cache.put("a", make_response())

    clock.advance(10.0)

    assert cache.get("a") is None
    assert cache.stats().expirations == 1
    assert cache.stats().size == 0


def test_hit_does_not_extend_ttl(cache, clock):
    cache.put("a", make_response())

    clock.advance(5)

    assert cache.get("a") is not None

    clock.advance(5)

    assert cache.get("a") is None


def test_replacement_resets_ttl(cache, clock):
    cache.put("a", make_response("first"))

    clock.advance(5)

    cache.put("a", make_response("second"))

    clock.advance(5)

    assert cache.get("a").query == "second"

    clock.advance(5)

    assert cache.get("a") is None


def test_lru_eviction(cache):
    for key in ["a", "b", "c"]:
        cache.put(key, make_response(key))

    cache.put("d", make_response("d"))

    assert cache.get("a") is None
    assert cache.get("b") is not None
    assert cache.get("c") is not None
    assert cache.get("d") is not None
    assert cache.stats().evictions == 1


def test_access_changes_lru_order(cache):
    for key in ["a", "b", "c"]:
        cache.put(key, make_response(key))

    cache.get("a")

    cache.put("d", make_response("d"))

    assert cache.get("b") is None
    assert cache.get("a") is not None


def test_replacement_changes_lru_order(cache):
    for key in ["a", "b", "c"]:
        cache.put(key, make_response(key))

    cache.put("a", make_response("updated"))
    cache.put("d", make_response("d"))

    assert cache.get("b") is None
    assert cache.get("a").query == "updated"


def test_expired_entries_removed_before_eviction(
    cache,
    clock,
):
    cache.put("a", make_response("a"))

    clock.advance(5)

    cache.put("b", make_response("b"))
    cache.put("c", make_response("c"))

    clock.advance(5)

    cache.put("d", make_response("d"))

    stats = cache.stats()

    assert stats.expirations == 1
    assert stats.evictions == 0
    assert stats.size == 3


def test_original_response_isolation(cache):
    response = make_response("original")

    cache.put("a", response)

    response.query = "modified"

    assert cache.get("a").query == "original"


def test_returned_response_isolation(cache):
    cache.put("a", make_response("original"))

    result = cache.get("a")
    result.query = "modified"

    assert cache.get("a").query == "original"


def test_hit_rate(cache):
    cache.put("a", make_response())

    cache.get("a")
    cache.get("a")
    cache.get("missing")

    assert cache.stats().hit_rate == pytest.approx(2 / 3)


def test_clear(cache):
    cache.put("a", make_response())
    cache.get("a")

    cache.clear()

    assert cache.stats().size == 0
    assert cache.stats().hits == 1
    assert cache.get("a") is None


def test_stats_removes_expired_entries(cache, clock):
    cache.put("a", make_response())

    clock.advance(10)

    stats = cache.stats()

    assert stats.size == 0
    assert stats.expirations == 1
    assert stats.misses == 0


def test_concurrent_reads(cache):
    cache.put("a", make_response())

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(
            executor.map(
                lambda _: cache.get("a"),
                range(100),
            )
        )

    assert all(result is not None for result in results)
    assert cache.stats().hits == 100


def test_concurrent_writes(cache):
    def write(index):
        key = str(index)
        cache.put(key, make_response(key))

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(write, range(100)))

    stats = cache.stats()

    assert stats.size == 3
    assert stats.evictions == 97


@pytest.mark.parametrize(
    "capacity",
    [0, -1, True, 1.5],
)
def test_invalid_capacity(capacity):
    with pytest.raises(ValueError):
        ResearchMetadataCache(max_entries=capacity)


@pytest.mark.parametrize(
    "ttl",
    [
        0,
        -1,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_ttl(ttl):
    with pytest.raises(ValueError):
        ResearchMetadataCache(ttl_seconds=ttl)
