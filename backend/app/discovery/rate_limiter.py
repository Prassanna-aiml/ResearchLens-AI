from collections.abc import Callable, Iterator
from contextlib import contextmanager
from math import isfinite
from threading import RLock
from time import monotonic, sleep


class ArxivCooldownError(RuntimeError):
    """The shared cooldown exceeds the caller's waiting budget."""


class ArxivRateLimiter:
    """Coordinate arXiv requests within one backend process."""

    def __init__(
        self,
        minimum_interval: float = 3.0,
        clock: Callable[[], float] = monotonic,
        sleeper: Callable[[float], None] = sleep,
    ):
        if not isfinite(minimum_interval) or minimum_interval < 0:
            raise ValueError("Minimum interval must be finite and nonnegative.")

        self.minimum_interval = minimum_interval
        self._clock = clock
        self._sleep = sleeper

        self._lock = RLock()
        self._next_allowed_at = 0.0

    def _wait_until_allowed(
        self,
        max_wait: float | None = None,
    ) -> float:
        """Wait while the caller holds the shared lock."""

        delay = max(
            0.0,
            self._next_allowed_at - self._clock(),
        )

        if max_wait is not None and delay > max_wait:
            raise ArxivCooldownError("arXiv cooldown exceeds the waiting budget.")

        if delay > 0:
            self._sleep(delay)

        return delay

    def wait(self) -> float:
        """Reserve a request slot for legacy callers."""

        with self._lock:
            delay = self._wait_until_allowed()

            self._next_allowed_at = self._clock() + self.minimum_interval

            return delay

    def defer(self, delay_seconds: float) -> None:
        """Extend the shared cooldown without shortening it."""

        if not isfinite(delay_seconds) or delay_seconds < 0:
            raise ValueError("Cooldown must be finite and nonnegative.")

        with self._lock:
            self._next_allowed_at = max(
                self._next_allowed_at,
                self._clock() + delay_seconds,
            )

    @contextmanager
    def request_slot(
        self,
        max_wait: float | None = None,
    ) -> Iterator[float]:
        """Hold exclusive access for an entire HTTP request."""

        if max_wait is not None and (not isfinite(max_wait) or max_wait < 0):
            raise ValueError("Waiting budget must be finite and nonnegative.")

        with self._lock:
            delay = self._wait_until_allowed(max_wait)

            try:
                yield delay

            finally:
                self._next_allowed_at = max(
                    self._next_allowed_at,
                    self._clock() + self.minimum_interval,
                )


arxiv_rate_limiter = ArxivRateLimiter()
