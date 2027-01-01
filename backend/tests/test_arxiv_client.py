from contextlib import nullcontext
from unittest.mock import Mock

import httpx
import pytest

from app.discovery.arxiv_client import (
    ArxivClient,
    ArxivRateLimitError,
    ArxivResponseError,
    ArxivResponseTooLargeError,
    ArxivUnavailableError,
)
from app.discovery.atom_parser import ArxivParseError
from app.discovery.query_builder import ResearchQueryError
from app.discovery.rate_limiter import ArxivRateLimiter
from app.models.discovery import ResearchSearchRequest

EMPTY_FEED = b"""
<feed
    xmlns="http://www.w3.org/2005/Atom"
    xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
>
    <opensearch:totalResults>0</opensearch:totalResults>
    <opensearch:startIndex>0</opensearch:startIndex>
</feed>
"""


@pytest.fixture
def request_model():
    return ResearchSearchRequest(
        query="attention",
    )


@pytest.fixture
def make_client():
    clients = []

    def factory(responses, **options):
        calls = []
        sleeper = Mock()
        limiter = Mock(spec=ArxivRateLimiter)
        limiter.request_slot.side_effect = lambda **kwargs: nullcontext(0.0)

        pending = iter(responses)

        def handler(request):
            calls.append(request)

            response = next(pending)

            if isinstance(response, Exception):
                raise response

            return response

        http_client = httpx.Client(transport=httpx.MockTransport(handler))

        clients.append(http_client)

        client = ArxivClient(
            client=http_client,
            rate_limiter=limiter,
            sleeper=sleeper,
            **options,
        )

        return client, calls, sleeper, limiter

    yield factory

    for client in clients:
        client.close()


def test_successful_search(
    make_client,
    request_model,
):
    client, calls, sleeper, limiter = make_client(
        [
            httpx.Response(
                200,
                content=EMPTY_FEED,
            )
        ]
    )

    result = client.search(request_model)

    assert result.total_results == 0
    assert result.papers == []
    assert result.search_time_ms >= 0
    assert len(calls) == 1
    assert limiter.request_slot.call_count == 1

    sleeper.assert_not_called()


def test_request_url_and_headers(
    make_client,
    request_model,
):
    client, calls, _, _ = make_client([httpx.Response(200, content=EMPTY_FEED)])

    client.search(request_model)

    request = calls[0]

    assert request.method == "GET"
    assert request.url.scheme == "https"
    assert request.url.host == "export.arxiv.org"
    assert request.url.path == "/api/query"

    assert request.url.params["search_query"] == 'all:"attention"'

    assert request.headers["User-Agent"] == ("ResearchLens-AI/0.1")


@pytest.mark.parametrize(
    "status",
    [429, 500, 502, 503, 504],
)
def test_retryable_status(
    make_client,
    request_model,
    status,
):
    client, calls, sleeper, limiter = make_client(
        [
            httpx.Response(status),
            httpx.Response(200, content=EMPTY_FEED),
        ]
    )

    result = client.search(request_model)

    assert result.total_results == 0
    assert len(calls) == 2
    assert limiter.request_slot.call_count == 2

    sleeper.assert_called_once_with(3.0)


def test_exponential_backoff(
    make_client,
    request_model,
):
    client, calls, sleeper, _ = make_client(
        [
            httpx.Response(503),
            httpx.Response(503),
            httpx.Response(200, content=EMPTY_FEED),
        ]
    )

    client.search(request_model)

    assert len(calls) == 3

    assert [call.args[0] for call in sleeper.call_args_list] == [3.0, 6.0]


def test_retry_after_header(
    make_client,
    request_model,
):
    client, _, sleeper, _ = make_client(
        [
            httpx.Response(
                429,
                headers={"Retry-After": "10"},
            ),
            httpx.Response(200, content=EMPTY_FEED),
        ]
    )

    client.search(request_model)

    sleeper.assert_called_once_with(10.0)


def test_retry_after_exceeds_budget(
    make_client,
    request_model,
):
    client, calls, sleeper, _ = make_client(
        [
            httpx.Response(
                429,
                headers={"Retry-After": "120"},
            )
        ]
    )

    with pytest.raises(ArxivUnavailableError):
        client.search(request_model)

    assert len(calls) == 1

    sleeper.assert_not_called()


@pytest.mark.parametrize(
    "value",
    [
        "-1",
        "invalid",
        "Wed, 01 Jan 2030 00:00:00 GMT",
        "999999999999999999999",
    ],
)
def test_unsupported_retry_after(
    make_client,
    request_model,
    value,
):
    client, calls, sleeper, _ = make_client(
        [
            httpx.Response(
                503,
                headers={"Retry-After": value},
            )
        ]
    )

    with pytest.raises(ArxivUnavailableError):
        client.search(request_model)

    assert len(calls) == 1

    sleeper.assert_not_called()


def test_rate_limit_exhausted(
    make_client,
    request_model,
):
    client, calls, sleeper, _ = make_client(
        [
            httpx.Response(429),
            httpx.Response(429),
            httpx.Response(429),
        ]
    )

    with pytest.raises(ArxivRateLimitError):
        client.search(request_model)

    assert len(calls) == 3
    assert sleeper.call_count == 2


def test_server_failure_exhausted(
    make_client,
    request_model,
):
    client, calls, sleeper, _ = make_client(
        [
            httpx.Response(503),
            httpx.Response(503),
            httpx.Response(503),
        ]
    )

    with pytest.raises(ArxivUnavailableError):
        client.search(request_model)

    assert len(calls) == 3
    assert sleeper.call_count == 2


@pytest.mark.parametrize(
    "status",
    [301, 302, 400, 401, 403, 404, 422],
)
def test_non_retryable_status(
    make_client,
    request_model,
    status,
):
    client, calls, sleeper, _ = make_client(
        [
            httpx.Response(
                status,
                headers={"Location": "https://example.com"},
            )
        ]
    )

    with pytest.raises(ArxivResponseError):
        client.search(request_model)

    assert len(calls) == 1

    sleeper.assert_not_called()


def test_transport_error_then_success(
    make_client,
    request_model,
):
    client, calls, sleeper, _ = make_client(
        [
            httpx.ConnectError("connection failed"),
            httpx.Response(200, content=EMPTY_FEED),
        ]
    )

    client.search(request_model)

    assert len(calls) == 2

    sleeper.assert_called_once_with(3.0)


def test_transport_error_exhausted(
    make_client,
    request_model,
):
    client, calls, _, _ = make_client(
        [
            httpx.ReadTimeout("timeout"),
            httpx.ReadTimeout("timeout"),
            httpx.ReadTimeout("timeout"),
        ]
    )

    with pytest.raises(ArxivUnavailableError):
        client.search(request_model)

    assert len(calls) == 3


def test_single_attempt(
    make_client,
    request_model,
):
    client, calls, sleeper, _ = make_client(
        [httpx.Response(503)],
        max_attempts=1,
    )

    with pytest.raises(ArxivUnavailableError):
        client.search(request_model)

    assert len(calls) == 1

    sleeper.assert_not_called()


def test_oversized_content_length(
    make_client,
    request_model,
):
    client, _, _, _ = make_client(
        [
            httpx.Response(
                200,
                content=b"x",
                headers={"Content-Length": str(ArxivClient.MAX_RESPONSE_BYTES + 1)},
            )
        ]
    )

    with pytest.raises(ArxivResponseTooLargeError):
        client.search(request_model)


class LargeStream(httpx.SyncByteStream):
    def __iter__(self):
        yield b"x" * (3 * 1024 * 1024)
        yield b"x" * (3 * 1024 * 1024)


def test_streaming_size_limit(
    make_client,
    request_model,
):
    client, _, _, _ = make_client(
        [
            httpx.Response(
                200,
                stream=LargeStream(),
            )
        ]
    )

    with pytest.raises(ArxivResponseTooLargeError):
        client.search(request_model)


@pytest.mark.parametrize(
    "length",
    ["invalid", "-1"],
)
def test_invalid_content_length(
    make_client,
    request_model,
    length,
):
    client, _, _, _ = make_client(
        [
            httpx.Response(
                200,
                content=b"x",
                headers={"Content-Length": length},
            )
        ]
    )

    with pytest.raises(ArxivResponseError):
        client.search(request_model)


def test_invalid_xml_not_retried(
    make_client,
    request_model,
):
    client, calls, sleeper, _ = make_client(
        [
            httpx.Response(
                200,
                content=b"<invalid>",
            )
        ]
    )

    with pytest.raises(ArxivParseError):
        client.search(request_model)

    assert len(calls) == 1

    sleeper.assert_not_called()


def test_invalid_query_never_contacts_arxiv(
    make_client,
):
    client, calls, _, limiter = make_client([])

    request = ResearchSearchRequest(
        query="all:attention",
    )

    with pytest.raises(ResearchQueryError):
        client.search(request)

    assert calls == []

    limiter.request_slot.assert_not_called()


def test_injected_client_not_closed(
    make_client,
):
    client, _, _, _ = make_client([])

    client.close()

    assert client.client.is_closed is False


def test_owned_client_closed():
    with ArxivClient() as client:
        assert client.client.is_closed is False

    assert client.client.is_closed is True


@pytest.mark.parametrize(
    "attempts",
    [0, 4, -1, True, 1.5],
)
def test_invalid_attempts(attempts):
    with pytest.raises(ValueError):
        ArxivClient(max_attempts=attempts)


@pytest.mark.parametrize(
    "backoff",
    [-1, float("nan"), float("inf")],
)
def test_invalid_backoff(backoff):
    with pytest.raises(ValueError):
        ArxivClient(retry_backoff=backoff)


@pytest.mark.parametrize(
    "delay",
    [1, float("nan"), float("inf")],
)
def test_invalid_maximum_retry_delay(delay):
    with pytest.raises(ValueError):
        ArxivClient(max_retry_delay=delay)
