from concurrent.futures import ThreadPoolExecutor
from threading import Event

import httpx
import pymupdf
import pytest

from app.discovery.arxiv_client import (
    ArxivClient,
    ArxivUnavailableError,
)
from app.discovery.pdf_downloader import (
    ArxivPDFDownloader,
    PDFDownloadUnavailableError,
)
from app.discovery.rate_limiter import ArxivRateLimiter

PAPER_ID = "1706.03762v7"

PARAMS = {
    "search_query": 'ti:"transformer"',
    "start": 0,
    "max_results": 1,
}

METADATA_BYTES = b"<feed>ResearchLens AI</feed>"


class ControlledStream(httpx.SyncByteStream):
    """Simulate a slow or interrupted HTTP response body."""

    def __init__(
        self,
        content,
        body_started,
        release_body,
        close_started,
        release_close,
        closed,
        fail_during_read=False,
    ):
        self.content = content
        self.body_started = body_started
        self.release_body = release_body
        self.close_started = close_started
        self.release_close = release_close
        self.closed = closed
        self.fail_during_read = fail_during_read

    def __iter__(self):
        midpoint = max(1, len(self.content) // 2)

        yield self.content[:midpoint]

        self.body_started.set()

        if not self.release_body.wait(timeout=5):
            raise RuntimeError("Test body release timed out.")

        if self.fail_during_read:
            raise httpx.ReadError("Simulated interrupted response stream.")

        yield self.content[midpoint:]

    def close(self):
        self.close_started.set()

        if not self.release_close.wait(timeout=5):
            raise RuntimeError("Test close release timed out.")

        self.closed.set()


@pytest.fixture
def pdf_bytes():
    with pymupdf.open() as document:
        page = document.new_page()

        page.insert_text(
            (72, 72),
            "ResearchLens AI streaming regression test.",
        )

        return document.tobytes()


@pytest.mark.parametrize(
    "first_kind",
    ["metadata", "pdf"],
)
@pytest.mark.parametrize(
    "fail_during_read",
    [False, True],
)
def test_lock_held_until_stream_closed(
    first_kind,
    fail_during_read,
    pdf_bytes,
):
    limiter = ArxivRateLimiter(
        minimum_interval=0.0,
    )

    body_started = Event()
    release_body = Event()

    close_started = Event()
    release_close = Event()
    closed = Event()

    second_attempting = Event()
    second_entered = Event()

    second_kind = "pdf" if first_kind == "metadata" else "metadata"

    def handler(request):
        kind = "metadata" if request.url.host == "export.arxiv.org" else "pdf"

        content = METADATA_BYTES if kind == "metadata" else pdf_bytes

        content_type = (
            "application/atom+xml" if kind == "metadata" else "application/pdf"
        )

        if kind == first_kind:
            stream = ControlledStream(
                content=content,
                body_started=body_started,
                release_body=release_body,
                close_started=close_started,
                release_close=release_close,
                closed=closed,
                fail_during_read=fail_during_read,
            )

            return httpx.Response(
                200,
                stream=stream,
                headers={
                    "Content-Type": content_type,
                    "Content-Length": str(len(content)),
                },
            )

        second_entered.set()

        assert closed.is_set(), (
            "Second request entered before first response stream was closed."
        )

        return httpx.Response(
            200,
            content=content,
            headers={
                "Content-Type": content_type,
            },
        )

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as metadata_http_client,
        httpx.Client(transport=httpx.MockTransport(handler)) as pdf_http_client,
    ):
        metadata = ArxivClient(
            client=metadata_http_client,
            rate_limiter=limiter,
            max_attempts=1,
        )

        pdf = ArxivPDFDownloader(
            client=pdf_http_client,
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
                assert body_started.wait(timeout=5)

                second = executor.submit(execute_second)

                assert second_attempting.wait(timeout=5)

                # Request B must not start while
                # Request A is reading its body.
                assert not second_entered.wait(timeout=0.1)

                release_body.set()

                assert close_started.wait(timeout=5)

                # Request B must also remain blocked
                # while Request A is closing.
                assert not second_entered.wait(timeout=0.1)

            finally:
                release_body.set()
                release_close.set()

            if fail_during_read:
                expected_error = (
                    ArxivUnavailableError
                    if first_kind == "metadata"
                    else PDFDownloadUnavailableError
                )

                with pytest.raises(expected_error):
                    first.result(timeout=5)

            else:
                first_result = first.result(timeout=5)

                if first_kind == "metadata":
                    assert first_result == METADATA_BYTES
                else:
                    assert first_result.content == pdf_bytes

            second_result = second.result(timeout=5)

            if second_kind == "metadata":
                assert second_result == METADATA_BYTES
            else:
                assert second_result.content == pdf_bytes

    assert closed.is_set()
    assert second_entered.is_set()
