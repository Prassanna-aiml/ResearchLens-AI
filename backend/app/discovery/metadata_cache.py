import math
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from time import monotonic

from app.models.discovery import ResearchSearchResponse


@dataclass(frozen=True)
class CacheEntry:
    response: ResearchSearchResponse
    expires_at: float


@dataclass(frozen=True)
class CacheStats:
    hits: int
    misses: int
    evictions: int
    expirations: int
    size: int
    capacity: int

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses

        return self.hits / total if total else 0.0


class ResearchMetadataCache:
    """Thread-safe, bounded TTL and LRU metadata cache."""

    def __init__(
        self,
        max_entries: int = 128,
        ttl_seconds: float = 900.0,
        clock: Callable[[], float] = monotonic,
    ):
        if (
            isinstance(max_entries, bool)
            or not isinstance(max_entries, int)
            or max_entries < 1
        ):
            raise ValueError("Invalid cache capacity.")

        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("Invalid cache TTL.")

        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._lock = Lock()

        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()

        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    def _purge_expired(self, now: float) -> None:
        expired_keys = [
            key for key, entry in self._entries.items() if entry.expires_at <= now
        ]

        for key in expired_keys:
            del self._entries[key]
            self._expirations += 1

    def get(
        self,
        key: str,
    ) -> ResearchSearchResponse | None:
        with self._lock:
            self._purge_expired(self._clock())

            entry = self._entries.get(key)

            if entry is None:
                self._misses += 1
                return None

            self._hits += 1
            self._entries.move_to_end(key)

            return entry.response.model_copy(deep=True)

    def put(
        self,
        key: str,
        response: ResearchSearchResponse,
    ) -> None:
        snapshot = response.model_copy(deep=True)

        with self._lock:
            now = self._clock()

            self._purge_expired(now)

            self._entries[key] = CacheEntry(
                response=snapshot,
                expires_at=now + self.ttl_seconds,
            )

            self._entries.move_to_end(key)

            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
                self._evictions += 1

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def stats(self) -> CacheStats:
        with self._lock:
            self._purge_expired(self._clock())

            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                expirations=self._expirations,
                size=len(self._entries),
                capacity=self.max_entries,
            )
