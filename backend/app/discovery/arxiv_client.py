import math
from collections.abc import Callable
from time import perf_counter, sleep

import httpx

from app.discovery.atom_parser import ArxivAtomParser
from app.discovery.query_builder import ArxivQueryBuilder
from app.discovery.rate_limiter import (
    ArxivCooldownError,
    ArxivRateLimiter,
    arxiv_rate_limiter,
)
from app.discovery.retry_after import (
    RetryAfterError,
    parse_retry_after,
)
from app.models.discovery import (
    ResearchSearchRequest,
    ResearchSearchResponse,
)


class ArxivClientError(RuntimeError):
    """Base exception for arXiv communication failures."""


class ArxivUnavailableError(ArxivClientError):
    """Raised when arXiv is temporarily unavailable."""


class ArxivRateLimitError(ArxivClientError):
    """Raised when arXiv rejects requests due to rate limits."""


class ArxivResponseError(ArxivClientError):
    """Raised for invalid HTTP responses."""


class ArxivResponseTooLargeError(ArxivResponseError):
    """Raised when a response exceeds its byte budget."""


class ArxivClient:
    API_URL = "https://export.arxiv.org/api/query"

    RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

    MAX_RESPONSE_BYTES = 5 * 1024 * 1024

    def __init__(
        self,
        client: httpx.Client | None = None,
        rate_limiter: ArxivRateLimiter | None = None,
        max_attempts: int = 3,
        retry_backoff: float = 3.0,
        max_retry_delay: float = 30.0,
        sleeper: Callable[[float], None] = sleep,
    ):
        if (
            isinstance(max_attempts, bool)
            or not isinstance(max_attempts, int)
            or not 1 <= max_attempts <= 3
        ):
            raise ValueError("Maximum attempts must be between 1 and 3.")

        if not math.isfinite(retry_backoff) or retry_backoff < 0:
            raise ValueError("Invalid retry backoff.")

        if not math.isfinite(max_retry_delay) or max_retry_delay < retry_backoff:
            raise ValueError("Invalid maximum retry delay.")

        self.max_attempts = max_attempts
        self.retry_backoff = retry_backoff
        self.max_retry_delay = max_retry_delay
        self._sleep = sleeper

        self.rate_limiter = (
            rate_limiter if rate_limiter is not None else arxiv_rate_limiter
        )

        self._owns_client = client is None

        self.client = (
            client
            if client is not None
            else httpx.Client(
                timeout=httpx.Timeout(
                    connect=10.0,
                    read=30.0,
                    write=10.0,
                    pool=10.0,
                ),
                limits=httpx.Limits(
                    max_connections=1,
                    max_keepalive_connections=1,
                ),
                follow_redirects=False,
                trust_env=False,
            )
        )

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self):
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        self.close()

    def retry_delay(
        self,
        attempt: int,
        retry_after: str | None = None,
    ) -> float:
        delay = min(
            self.retry_backoff * (2 ** (attempt - 1)),
            self.max_retry_delay,
        )

        try:
            server_delay = parse_retry_after(retry_after)
        except RetryAfterError as exc:
            raise ArxivUnavailableError(
                "arXiv requested an unsupported retry delay."
            ) from exc

        if server_delay is not None:
            delay = max(delay, server_delay)

        if delay > self.max_retry_delay:
            raise ArxivUnavailableError("arXiv requested a longer cooldown.")

        return delay

    def read_response(
        self,
        response: httpx.Response,
    ) -> bytes:
        content_length = response.headers.get("Content-Length")

        if content_length is not None:
            try:
                declared_size = int(content_length)
            except ValueError as exc:
                raise ArxivResponseError("Invalid response content length.") from exc

            if declared_size < 0:
                raise ArxivResponseError("Invalid response content length.")

            if declared_size > self.MAX_RESPONSE_BYTES:
                raise ArxivResponseTooLargeError("arXiv response exceeds size limit.")

        content = bytearray()

        for chunk in response.iter_bytes(chunk_size=65536):
            if len(content) + len(chunk) > self.MAX_RESPONSE_BYTES:
                raise ArxivResponseTooLargeError("arXiv response exceeds size limit.")

            content.extend(chunk)

        return bytes(content)

    def fetch(
        self,
        params: dict[str, str | int],
    ) -> bytes:
        for attempt in range(1, self.max_attempts + 1):
            try:
                with self.rate_limiter.request_slot(
                    max_wait=self.max_retry_delay,
                ):
                    try:
                        with self.client.stream(
                            "GET",
                            self.API_URL,
                            params=params,
                            headers={
                                "Accept": ("application/atom+xml, application/xml"),
                                "User-Agent": "ResearchLens-AI/0.1",
                            },
                            follow_redirects=False,
                        ) as response:
                            status = response.status_code

                            if status == 200:
                                return self.read_response(response)

                            if status not in self.RETRYABLE_STATUS_CODES:
                                raise ArxivResponseError(
                                    f"Unexpected arXiv HTTP status: {status}."
                                )

                            retry_after = response.headers.get("Retry-After")

                            try:
                                server_delay = parse_retry_after(retry_after)
                            except RetryAfterError as exc:
                                raise ArxivUnavailableError(
                                    "arXiv requested an unsupported retry delay."
                                ) from exc

                            if server_delay is not None:
                                self.rate_limiter.defer(server_delay)

                            if attempt == self.max_attempts:
                                if status == 429:
                                    raise ArxivRateLimitError(
                                        "arXiv request rate limit exceeded."
                                    )

                                raise ArxivUnavailableError(
                                    "arXiv is temporarily unavailable."
                                )

                            delay = self.retry_delay(attempt, retry_after)
                            self.rate_limiter.defer(delay)

                    except httpx.TransportError as exc:
                        if attempt == self.max_attempts:
                            raise ArxivUnavailableError(
                                "Unable to communicate with arXiv."
                            ) from exc

                        delay = self.retry_delay(attempt)
                        self.rate_limiter.defer(delay)

            except ArxivCooldownError as exc:
                raise ArxivRateLimitError(
                    "arXiv is currently in a cooldown period."
                ) from exc

            self._sleep(delay)

        raise ArxivUnavailableError("arXiv request attempt budget exhausted.")

    def search(
        self,
        request: ResearchSearchRequest,
    ) -> ResearchSearchResponse:
        started = perf_counter()

        params = ArxivQueryBuilder.build_params(request)

        content = self.fetch(params)

        result = ArxivAtomParser.parse(
            content,
            request,
        )

        elapsed = (perf_counter() - started) * 1000

        return result.model_copy(update={"search_time_ms": elapsed})
