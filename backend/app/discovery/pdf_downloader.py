from hashlib import sha256
from math import isfinite
from time import perf_counter

import httpx
import pymupdf

from app.core.config import settings
from app.discovery.downloaded_pdf import DownloadedPDF
from app.discovery.identifiers import ArxivIdentifier
from app.discovery.rate_limiter import (
    ArxivCooldownError,
    ArxivRateLimiter,
    arxiv_rate_limiter,
)
from app.discovery.retry_after import (
    RetryAfterError,
    parse_retry_after,
)


class PDFDownloadError(RuntimeError):
    """Base exception for controlled PDF downloads."""


class PDFTooLargeError(PDFDownloadError):
    """PDF exceeds the configured size limit."""


class PDFValidationError(PDFDownloadError):
    """Downloaded content is not an acceptable PDF."""


class PDFNotFoundError(PDFDownloadError):
    """Requested arXiv PDF does not exist."""


class PDFDownloadUnavailableError(PDFDownloadError):
    """Remote PDF service is unavailable."""


class PDFDownloadRateLimitError(PDFDownloadError):
    """Remote PDF service rejected request frequency."""


class ArxivPDFDownloader:
    """Download PDFs only from canonical arXiv URLs."""

    MAX_PDF_BYTES = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    ALLOWED_CONTENT_TYPES = frozenset(
        {
            "application/pdf",
            "application/octet-stream",
        }
    )

    def __init__(
        self,
        client: httpx.Client | None = None,
        rate_limiter: ArxivRateLimiter | None = None,
        max_bytes: int = MAX_PDF_BYTES,
        max_pages: int = settings.MAX_PDF_PAGES,
        timeout_seconds: float = 30.0,
        max_download_seconds: float = 90.0,
    ):
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or not 1 <= max_bytes <= self.MAX_PDF_BYTES
        ):
            raise ValueError("Invalid PDF byte limit.")

        if (
            isinstance(max_pages, bool)
            or not isinstance(max_pages, int)
            or max_pages < 1
        ):
            raise ValueError("Invalid PDF page limit.")

        for value in (
            timeout_seconds,
            max_download_seconds,
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError("Invalid download timeout.")

        self.max_bytes = max_bytes
        self.max_pages = max_pages
        self.max_download_seconds = max_download_seconds

        self.rate_limiter = (
            rate_limiter if rate_limiter is not None else arxiv_rate_limiter
        )

        self._owns_client = client is None

        self.client = (
            client
            if client is not None
            else httpx.Client(
                timeout=httpx.Timeout(timeout_seconds),
                follow_redirects=False,
                trust_env=False,
                headers={
                    "User-Agent": "ResearchLens-AI/1.0",
                },
            )
        )

    def close(self):
        if self._owns_client:
            self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    @staticmethod
    def validate_status(status: int):
        if status == 200:
            return

        if status == 404:
            raise PDFNotFoundError("Requested arXiv PDF was not found.")

        if status == 429:
            raise PDFDownloadRateLimitError("arXiv PDF rate limit exceeded.")

        if status >= 500:
            raise PDFDownloadUnavailableError("arXiv PDF service is unavailable.")

        raise PDFDownloadError(f"Unexpected PDF HTTP status: {status}.")

    def validate_headers(
        self,
        response: httpx.Response,
    ) -> int | None:
        content_type = (
            response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        )

        if content_type not in self.ALLOWED_CONTENT_TYPES:
            raise PDFValidationError("Unexpected PDF content type.")

        encoding = response.headers.get("Content-Encoding", "identity").strip().lower()

        if encoding != "identity":
            raise PDFValidationError("Unexpected PDF content encoding.")

        content_length = response.headers.get("Content-Length")

        if content_length is None:
            return None

        try:
            size = int(content_length)

        except ValueError as exc:
            raise PDFValidationError("Invalid PDF content length.") from exc

        if size <= 0:
            raise PDFValidationError("Invalid PDF content length.")

        if size > self.max_bytes:
            raise PDFTooLargeError("PDF exceeds maximum download size.")

        return size

    def read_response(
        self,
        response: httpx.Response,
        started: float,
    ) -> bytes:
        expected_size = self.validate_headers(response)

        buffer = bytearray()

        for chunk in response.iter_bytes(chunk_size=64 * 1024):
            if perf_counter() - started > self.max_download_seconds:
                raise PDFDownloadUnavailableError("PDF download duration exceeded.")

            if len(buffer) + len(chunk) > self.max_bytes:
                raise PDFTooLargeError("PDF exceeds maximum download size.")

            buffer.extend(chunk)

        if perf_counter() - started > self.max_download_seconds:
            raise PDFDownloadUnavailableError("PDF download duration exceeded.")

        if expected_size is not None and len(buffer) != expected_size:
            raise PDFValidationError("PDF content length mismatch.")

        if not buffer.startswith(b"%PDF-"):
            raise PDFValidationError("Invalid PDF signature.")

        return bytes(buffer)

    def validate_pdf(self, content: bytes) -> int:
        try:
            with pymupdf.open(
                stream=content,
                filetype="pdf",
            ) as document:
                if not document.is_pdf:
                    raise PDFValidationError("Downloaded document is not a PDF.")

                if document.needs_pass:
                    raise PDFValidationError("Encrypted PDFs are unsupported.")

                if document.is_repaired:
                    raise PDFValidationError("Damaged PDF required repair.")

                page_count = document.page_count

                if not 1 <= page_count <= self.max_pages:
                    raise PDFValidationError("PDF page count exceeds allowed limits.")

                return page_count

        except PDFValidationError:
            raise

        except (RuntimeError, ValueError) as exc:
            raise PDFValidationError("Unable to parse downloaded PDF.") from exc

    def download(self, identifier: str) -> DownloadedPDF:
        started = perf_counter()

        arxiv_id = ArxivIdentifier.normalize(identifier)
        url = ArxivIdentifier.pdf_url(arxiv_id)

        try:
            with self.rate_limiter.request_slot(
                max_wait=min(30.0, self.max_download_seconds),
            ):
                if perf_counter() - started > self.max_download_seconds:
                    raise PDFDownloadUnavailableError("PDF download duration exceeded.")

                with self.client.stream(
                    "GET",
                    url,
                    follow_redirects=False,
                    headers={
                        "Accept": "application/pdf",
                        "Accept-Encoding": "identity",
                    },
                ) as response:
                    if response.status_code in {429, 503}:
                        try:
                            delay = parse_retry_after(
                                response.headers.get("Retry-After")
                            )
                        except RetryAfterError:
                            delay = None

                        if delay is not None:
                            self.rate_limiter.defer(delay)

                    self.validate_status(response.status_code)

                    content = self.read_response(
                        response,
                        started,
                    )

        except ArxivCooldownError as exc:
            raise PDFDownloadRateLimitError(
                "arXiv is currently in a cooldown period."
            ) from exc

        except httpx.TransportError as exc:
            raise PDFDownloadUnavailableError("Unable to download arXiv PDF.") from exc

        page_count = self.validate_pdf(content)

        return DownloadedPDF(
            arxiv_id=arxiv_id,
            filename=arxiv_id.replace("/", "_") + ".pdf",
            source_url=url,
            content=content,
            size_bytes=len(content),
            content_sha256=sha256(content).hexdigest(),
            page_count=page_count,
            download_time_ms=(perf_counter() - started) * 1000,
        )
