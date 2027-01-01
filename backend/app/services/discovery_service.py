from concurrent.futures import Future
from threading import Lock
from time import perf_counter

from app.discovery.arxiv_client import ArxivClient
from app.discovery.cache_key import ResearchCacheKey
from app.discovery.metadata_cache import (
    ResearchMetadataCache,
)
from app.models.discovery import (
    ResearchSearchRequest,
    ResearchSearchResponse,
)


class ResearchDiscoveryService:
    """Coordinate cached and coalesced research discovery."""

    def __init__(
        self,
        client: ArxivClient | None = None,
        cache: ResearchMetadataCache | None = None,
    ):
        self._client = client

        self.cache = cache if cache is not None else ResearchMetadataCache()

        self._lock = Lock()

        self._inflight: dict[
            str,
            Future[ResearchSearchResponse],
        ] = {}

    def _fetch(
        self,
        request: ResearchSearchRequest,
    ) -> ResearchSearchResponse:
        if self._client is not None:
            return self._client.search(request)

        with ArxivClient() as client:
            return client.search(request)

    @staticmethod
    def _build_response(
        response: ResearchSearchResponse,
        request: ResearchSearchRequest,
        started: float,
        cached: bool,
    ) -> ResearchSearchResponse:
        elapsed = (perf_counter() - started) * 1000

        return response.model_copy(
            deep=True,
            update={
                "query": request.query,
                "cached": cached,
                "search_time_ms": elapsed,
            },
        )

    def search(
        self,
        request: ResearchSearchRequest,
    ) -> ResearchSearchResponse:
        started = perf_counter()

        request = request.model_copy(deep=True)

        key = ResearchCacheKey.build(request)

        with self._lock:
            cached_response = self.cache.get(key)

            if cached_response is not None:
                return self._build_response(
                    cached_response,
                    request,
                    started,
                    cached=True,
                )

            future = self._inflight.get(key)

            leader = future is None

            if future is None:
                future = Future()
                self._inflight[key] = future

        if not leader:
            response = future.result()

            return self._build_response(
                response,
                request,
                started,
                cached=False,
            )

        try:
            response = self._fetch(request)

            self.cache.put(key, response)

            future.set_result(response.model_copy(deep=True))

            return self._build_response(
                response,
                request,
                started,
                cached=False,
            )

        except BaseException as exc:
            if not future.done():
                future.set_exception(exc)

            raise

        finally:
            with self._lock:
                self._inflight.pop(key, None)
