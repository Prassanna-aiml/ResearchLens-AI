from contextlib import nullcontext
from hashlib import sha256
from unittest.mock import Mock

import httpx
import pymupdf
import pytest

from app.discovery.identifiers import ArxivIdentifierError
from app.discovery.pdf_downloader import (
    ArxivPDFDownloader,
    PDFDownloadError,
    PDFDownloadRateLimitError,
    PDFDownloadUnavailableError,
    PDFNotFoundError,
    PDFTooLargeError,
    PDFValidationError,
)


@pytest.fixture
def pdf_bytes():
    with pymupdf.open() as document:
        page = document.new_page()

        page.insert_text(
            (72, 72),
            "ResearchLens AI test document.",
        )

        return document.tobytes()


@pytest.fixture
def make_downloader():
    clients = []

    def factory(handler, **kwargs):
        calls = []

        def transport(request):
            calls.append(request)

            return handler(request)

        client = httpx.Client(transport=httpx.MockTransport(transport))

        clients.append(client)

        limiter = Mock()
        limiter.request_slot.side_effect = lambda **kwargs: nullcontext(0.0)

        downloader = ArxivPDFDownloader(
            client=client,
            rate_limiter=limiter,
            **kwargs,
        )

        return downloader, calls, limiter

    yield factory

    for client in clients:
        client.close()


def pdf_response(content, **headers):
    return httpx.Response(
        200,
        content=content,
        headers={
            "Content-Type": "application/pdf",
            **headers,
        },
    )


def test_successful_download(
    make_downloader,
    pdf_bytes,
):
    downloader, calls, limiter = make_downloader(lambda _: pdf_response(pdf_bytes))

    result = downloader.download("1706.03762v7")

    assert result.arxiv_id == "1706.03762v7"
    assert result.filename == "1706.03762v7.pdf"
    assert result.content == pdf_bytes
    assert result.size_bytes == len(pdf_bytes)
    assert result.page_count == 1

    assert result.content_sha256 == sha256(pdf_bytes).hexdigest()

    assert result.download_time_ms >= 0

    assert str(calls[0].url) == ("https://arxiv.org/pdf/1706.03762v7")

    assert len(calls) == 1
    limiter.request_slot.assert_called_once()


def test_abstract_url_input(
    make_downloader,
    pdf_bytes,
):
    downloader, calls, _ = make_downloader(lambda _: pdf_response(pdf_bytes))

    result = downloader.download("https://arxiv.org/abs/1706.03762v7")

    assert result.arxiv_id == "1706.03762v7"

    assert str(calls[0].url) == ("https://arxiv.org/pdf/1706.03762v7")


def test_legacy_filename(
    make_downloader,
    pdf_bytes,
):
    downloader, _, _ = make_downloader(lambda _: pdf_response(pdf_bytes))

    result = downloader.download("hep-th/9901001v2")

    assert result.filename == "hep-th_9901001v2.pdf"


@pytest.mark.parametrize(
    "identifier",
    [
        "../secret",
        "https://evil.example/pdf/1706.03762",
        "http://127.0.0.1/pdf/1706.03762",
        "https://arxiv.org.evil.example/pdf/1706.03762",
        "file:///etc/passwd",
    ],
)
def test_untrusted_identifier(
    make_downloader,
    identifier,
):
    downloader, calls, limiter = make_downloader(lambda _: httpx.Response(200))

    with pytest.raises(ArxivIdentifierError):
        downloader.download(identifier)

    assert calls == []
    limiter.request_slot.assert_not_called()


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (301, PDFDownloadError),
        (302, PDFDownloadError),
        (403, PDFDownloadError),
        (404, PDFNotFoundError),
        (429, PDFDownloadRateLimitError),
        (500, PDFDownloadUnavailableError),
        (503, PDFDownloadUnavailableError),
    ],
)
def test_http_status(
    make_downloader,
    status,
    error,
):
    downloader, calls, _ = make_downloader(
        lambda _: httpx.Response(
            status,
            headers={"Location": "https://evil.example"},
        )
    )

    with pytest.raises(error):
        downloader.download("1706.03762")

    assert len(calls) == 1


def test_redirect_not_followed(
    make_downloader,
):
    downloader, calls, _ = make_downloader(
        lambda _: httpx.Response(
            302,
            headers={"Location": "http://127.0.0.1/private"},
        )
    )

    with pytest.raises(PDFDownloadError):
        downloader.download("1706.03762")

    assert len(calls) == 1
    assert calls[0].url.host == "arxiv.org"


def test_html_rejected(make_downloader):
    downloader, _, _ = make_downloader(
        lambda _: httpx.Response(
            200,
            content=b"<html>Error</html>",
            headers={"Content-Type": "text/html"},
        )
    )

    with pytest.raises(
        PDFValidationError,
        match="content type",
    ):
        downloader.download("1706.03762")


def test_fake_pdf_rejected(make_downloader):
    downloader, _, _ = make_downloader(lambda _: pdf_response(b"not a PDF"))

    with pytest.raises(
        PDFValidationError,
        match="signature",
    ):
        downloader.download("1706.03762")


def test_corrupted_pdf_rejected(make_downloader):
    downloader, _, _ = make_downloader(
        lambda _: pdf_response(b"%PDF-1.7\ninvalid content")
    )

    with pytest.raises(PDFValidationError):
        downloader.download("1706.03762")


def test_octet_stream_accepted(
    make_downloader,
    pdf_bytes,
):
    downloader, _, _ = make_downloader(
        lambda _: pdf_response(
            pdf_bytes,
            **{"Content-Type": "application/octet-stream"},
        )
    )

    result = downloader.download("1706.03762")

    assert result.content == pdf_bytes


def test_oversized_content_length(
    make_downloader,
):
    downloader, _, _ = make_downloader(
        lambda _: pdf_response(
            b"%PDF-",
            **{"Content-Length": "10000"},
        ),
        max_bytes=100,
    )

    with pytest.raises(PDFTooLargeError):
        downloader.download("1706.03762")


class MockByteStream(httpx.SyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks

    def __iter__(self):
        yield from self.chunks


def test_streaming_size_limit(
    make_downloader,
):
    downloader, _, _ = make_downloader(
        lambda _: httpx.Response(
            200,
            headers={"Content-Type": "application/pdf"},
            stream=MockByteStream(
                [
                    b"%PDF-",
                    b"x" * 80,
                    b"x" * 80,
                ]
            ),
        ),
        max_bytes=100,
    )

    with pytest.raises(PDFTooLargeError):
        downloader.download("1706.03762")


@pytest.mark.parametrize(
    "length",
    ["invalid", "-1", "0"],
)
def test_invalid_content_length(
    make_downloader,
    pdf_bytes,
    length,
):
    downloader, _, _ = make_downloader(
        lambda _: pdf_response(
            pdf_bytes,
            **{"Content-Length": length},
        )
    )

    with pytest.raises(PDFValidationError):
        downloader.download("1706.03762")


def test_content_length_mismatch(
    make_downloader,
    pdf_bytes,
):
    downloader, _, _ = make_downloader(
        lambda _: pdf_response(
            pdf_bytes,
            **{"Content-Length": str(len(pdf_bytes) + 1)},
        )
    )

    with pytest.raises(
        PDFValidationError,
        match="length mismatch",
    ):
        downloader.download("1706.03762")


def test_missing_content_length(
    make_downloader,
    pdf_bytes,
):
    downloader, _, _ = make_downloader(
        lambda _: httpx.Response(
            200,
            headers={"Content-Type": "application/pdf"},
            stream=MockByteStream([pdf_bytes]),
        )
    )

    result = downloader.download("1706.03762")

    assert result.content == pdf_bytes


def test_unexpected_encoding(
    make_downloader,
    pdf_bytes,
):
    downloader, _, _ = make_downloader(
        lambda _: httpx.Response(
            200,
            headers={
                "Content-Type": "application/pdf",
                "Content-Encoding": "gzip",
            },
            stream=MockByteStream([pdf_bytes]),
        )
    )

    with pytest.raises(
        PDFValidationError,
        match="encoding",
    ):
        downloader.download("1706.03762")


def test_encrypted_pdf(make_downloader):
    with pymupdf.open() as document:
        document.new_page()

        encrypted = document.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner-password",
            user_pw="user-password",
        )

    downloader, _, _ = make_downloader(lambda _: pdf_response(encrypted))

    with pytest.raises(
        PDFValidationError,
        match="Encrypted",
    ):
        downloader.download("1706.03762")


def test_page_limit(make_downloader):
    with pymupdf.open() as document:
        document.new_page()
        document.new_page()

        content = document.tobytes()

    downloader, _, _ = make_downloader(
        lambda _: pdf_response(content),
        max_pages=1,
    )

    with pytest.raises(
        PDFValidationError,
        match="page count",
    ):
        downloader.download("1706.03762")


def test_transport_error(make_downloader):
    def fail(request):
        raise httpx.ConnectError(
            "Network unavailable",
            request=request,
        )

    downloader, _, _ = make_downloader(fail)

    with pytest.raises(PDFDownloadUnavailableError):
        downloader.download("1706.03762")


def test_owned_client_closed():
    with ArxivPDFDownloader() as downloader:
        assert not downloader.client.is_closed

    assert downloader.client.is_closed


def test_injected_client_not_closed(
    make_downloader,
):
    downloader, _, _ = make_downloader(lambda _: httpx.Response(200))

    downloader.close()

    assert not downloader.client.is_closed


@pytest.mark.parametrize(
    "limit",
    [0, -1, True, 1.5, 26 * 1024 * 1024],
)
def test_invalid_byte_limit(limit):
    with pytest.raises(ValueError):
        ArxivPDFDownloader(max_bytes=limit)


@pytest.mark.parametrize(
    "limit",
    [0, -1, True, 1.5],
)
def test_invalid_page_limit(limit):
    with pytest.raises(ValueError):
        ArxivPDFDownloader(max_pages=limit)


@pytest.mark.parametrize(
    "timeout",
    [0, -1, float("inf"), float("nan")],
)
def test_invalid_timeout(timeout):
    with pytest.raises(ValueError):
        ArxivPDFDownloader(timeout_seconds=timeout)
