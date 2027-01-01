from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from time import sleep

import httpx
import pymupdf
import pytest

from app.discovery.arxiv_client import (
    ArxivClient,
    ArxivRateLimitError,
    ArxivUnavailableError,
)
from app.discovery.pdf_downloader import (
    ArxivPDFDownloader,
    PDFDownloadRateLimitError,
    PDFDownloadUnavailableError,
)
from app.discovery.rate_limiter import (
    ArxivRateLimiter,
    arxiv_rate_limiter,
)

PAPER_ID = "1706.03762v7"

PARAMS = {
    "search_query": 'ti:"transformer"',
    "start": 0,
    "max_results": 1,
}

METADATA_BYTES = b"<feed>test metadata</feed>"


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def pdf_bytes():
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text(
            (72, 72),
            "ResearchLens AI concurrency test.",
        )
        return document.tobytes()


@pytest.fixture
def fake_clock():
    return FakeClock()


@pytest.fixture
def limiter(fake_clock):
    return ArxivRateLimiter(
        minimum_interval=3.0,
        clock=fake_clock,
        sleeper=fake_clock.sleep,
    )


def metadata_response():
    return httpx.Response(
        200,
        content=METADATA_BYTES,
        headers={
            "Content-Type": "application/atom+xml",
        },
    )


def pdf_response(content):
    return httpx.Response(
        200,
        content=content,
        headers={
            "Content-Type": "application/pdf",
        },
    )


def test_default_clients_share_limiter():
    with (
        ArxivClient() as metadata,
        ArxivPDFDownloader() as pdf,
    ):
        assert metadata.rate_limiter is arxiv_rate_limiter
        assert pdf.rate_limiter is arxiv_rate_limiter


@pytest.mark.parametrize(
    "first_kind",
    ["metadata", "pdf"],
)
def test_cross_client_requests_are_serialized(
    first_kind,
    pdf_bytes,
):
    limiter = ArxivRateLimiter(
        minimum_interval=0.0,
    )

    first_entered = Event()
    release_first = Event()
    second_attempting = Event()
    second_entered = Event()

    second_kind = "pdf" if first_kind == "metadata" else "metadata"

    def handler(request):
        kind = "metadata" if request.url.host == "export.arxiv.org" else "pdf"

        if kind == first_kind:
            first_entered.set()

            assert release_first.wait(timeout=5)

        else:
            second_entered.set()

        if kind == "metadata":
            return metadata_response()

        return pdf_response(pdf_bytes)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        metadata = ArxivClient(
            client=http_client,
            rate_limiter=limiter,
            max_attempts=1,
        )

        pdf = ArxivPDFDownloader(
            client=http_client,
            rate_limiter=limiter,
        )

        def execute(kind):
            if kind == "metadata":
                return metadata.fetch(PARAMS)

            return pdf.download(PAPER_ID)

        def execute_second():
            second_attempting.set()
            return execute(second_kind)

        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(
                execute,
                first_kind,
            )

            try:
                assert first_entered.wait(timeout=5)

                second = executor.submit(execute_second)

                assert second_attempting.wait(timeout=5)

                assert not second_entered.wait(timeout=0.1)

            finally:
                release_first.set()

            first.result(timeout=5)
            second.result(timeout=5)

    assert second_entered.is_set()


def test_mixed_concurrent_requests_never_overlap(
    pdf_bytes,
):
    limiter = ArxivRateLimiter(
        minimum_interval=0.0,
    )

    counter_lock = Lock()

    active = 0
    peak_active = 0
    completed = []

    def handler(request):
        nonlocal active, peak_active

        with counter_lock:
            active += 1
            peak_active = max(
                peak_active,
                active,
            )

        try:
            sleep(0.005)

            if request.url.host == "export.arxiv.org":
                return metadata_response()

            return pdf_response(pdf_bytes)

        finally:
            with counter_lock:
                active -= 1
                completed.append(str(request.url))

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        metadata = ArxivClient(
            client=http_client,
            rate_limiter=limiter,
            max_attempts=1,
        )

        pdf = ArxivPDFDownloader(
            client=http_client,
            rate_limiter=limiter,
        )

        def worker(index):
            if index % 2 == 0:
                return metadata.fetch(PARAMS)

            return pdf.download(PAPER_ID)

        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(worker, range(20)))

    assert len(results) == 20
    assert len(completed) == 20
    assert active == 0
    assert peak_active == 1


@pytest.mark.parametrize(
    "status",
    [429, 503],
)
def test_metadata_cooldown_blocks_pdf(
    limiter,
    fake_clock,
    status,
):
    calls = []

    def handler(request):
        calls.append(request.url.host)

        return httpx.Response(
            status,
            headers={"Retry-After": "120"},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        metadata = ArxivClient(
            client=http_client,
            rate_limiter=limiter,
            max_attempts=1,
        )

        pdf = ArxivPDFDownloader(
            client=http_client,
            rate_limiter=limiter,
        )

        expected_error = ArxivRateLimitError if status == 429 else ArxivUnavailableError

        with pytest.raises(expected_error):
            metadata.fetch(PARAMS)

        with pytest.raises(PDFDownloadRateLimitError):
            pdf.download(PAPER_ID)

    assert calls == ["export.arxiv.org"]
    assert fake_clock.sleeps == []


@pytest.mark.parametrize(
    "status",
    [429, 503],
)
def test_pdf_cooldown_blocks_metadata(
    limiter,
    fake_clock,
    status,
):
    calls = []

    def handler(request):
        calls.append(request.url.host)

        return httpx.Response(
            status,
            headers={"Retry-After": "120"},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        metadata = ArxivClient(
            client=http_client,
            rate_limiter=limiter,
            max_attempts=1,
        )

        pdf = ArxivPDFDownloader(
            client=http_client,
            rate_limiter=limiter,
        )

        expected_error = (
            PDFDownloadRateLimitError if status == 429 else PDFDownloadUnavailableError
        )

        with pytest.raises(expected_error):
            pdf.download(PAPER_ID)

        with pytest.raises(ArxivRateLimitError):
            metadata.fetch(PARAMS)

    assert calls == ["arxiv.org"]
    assert fake_clock.sleeps == []


def test_final_metadata_retry_preserves_cooldown(
    limiter,
    fake_clock,
):
    calls = []

    def handler(request):
        calls.append(request.url.host)

        retry_after = "3" if len(calls) == 1 else "120"

        return httpx.Response(
            429,
            headers={
                "Retry-After": retry_after,
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        metadata = ArxivClient(
            client=http_client,
            rate_limiter=limiter,
            max_attempts=2,
            sleeper=fake_clock.sleep,
        )

        pdf = ArxivPDFDownloader(
            client=http_client,
            rate_limiter=limiter,
        )

        with pytest.raises(ArxivRateLimitError):
            metadata.fetch(PARAMS)

        with pytest.raises(PDFDownloadRateLimitError):
            pdf.download(PAPER_ID)

    assert calls == [
        "export.arxiv.org",
        "export.arxiv.org",
    ]

    assert fake_clock.now == 3.0


def test_excessive_cooldown_prevents_network_access(
    limiter,
    fake_clock,
):
    limiter.defer(3600.0)

    def handler(request):
        pytest.fail(f"Unexpected network request: {request.url}")

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        metadata = ArxivClient(
            client=http_client,
            rate_limiter=limiter,
        )

        pdf = ArxivPDFDownloader(
            client=http_client,
            rate_limiter=limiter,
        )

        with pytest.raises(ArxivRateLimitError):
            metadata.fetch(PARAMS)

        with pytest.raises(PDFDownloadRateLimitError):
            pdf.download(PAPER_ID)

    assert fake_clock.now == 0.0
    assert fake_clock.sleeps == []


def test_network_exception_releases_shared_lock(
    limiter,
    fake_clock,
    pdf_bytes,
):
    def handler(request):
        if request.url.host == "export.arxiv.org":
            raise httpx.ConnectError(
                "Simulated network failure.",
                request=request,
            )

        return pdf_response(pdf_bytes)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        metadata = ArxivClient(
            client=http_client,
            rate_limiter=limiter,
            max_attempts=1,
        )

        pdf = ArxivPDFDownloader(
            client=http_client,
            rate_limiter=limiter,
        )

        with pytest.raises(ArxivUnavailableError):
            metadata.fetch(PARAMS)

        result = pdf.download(PAPER_ID)

    assert result.page_count == 1
    assert result.content == pdf_bytes
    assert fake_clock.now == 3.0


def test_requests_resume_after_shared_cooldown(
    limiter,
    fake_clock,
    pdf_bytes,
):
    limiter.defer(120.0)

    fake_clock.now = 115.0

    calls = []

    def handler(request):
        calls.append(fake_clock.now)
        return pdf_response(pdf_bytes)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        pdf = ArxivPDFDownloader(
            client=http_client,
            rate_limiter=limiter,
        )

        result = pdf.download(PAPER_ID)

    assert result.page_count == 1
    assert calls == [120.0]
    assert fake_clock.sleeps == [5.0]
