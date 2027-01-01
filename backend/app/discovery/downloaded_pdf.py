from dataclasses import dataclass
from hashlib import sha256
from math import isfinite

from app.discovery.identifiers import ArxivIdentifier


@dataclass(frozen=True, slots=True)
class DownloadedPDF:
    """Validated research PDF held in memory."""

    arxiv_id: str
    filename: str
    source_url: str
    content: bytes
    size_bytes: int
    content_sha256: str
    page_count: int
    download_time_ms: float

    def __post_init__(self):
        identifier = ArxivIdentifier.normalize(self.arxiv_id)

        if identifier != self.arxiv_id:
            raise ValueError("Expected canonical arXiv identifier.")

        expected_filename = identifier.replace("/", "_") + ".pdf"

        if self.filename != expected_filename:
            raise ValueError("Invalid PDF filename.")

        if self.source_url != ArxivIdentifier.pdf_url(identifier):
            raise ValueError("Invalid PDF source URL.")

        if not isinstance(self.content, bytes):
            raise TypeError("Expected immutable PDF bytes.")

        if not self.content.startswith(b"%PDF-"):
            raise ValueError("Invalid PDF signature.")

        if self.size_bytes != len(self.content):
            raise ValueError("PDF size mismatch.")

        if self.content_sha256 != sha256(self.content).hexdigest():
            raise ValueError("PDF checksum mismatch.")

        if self.page_count < 1:
            raise ValueError("Invalid PDF page count.")

        if not isfinite(self.download_time_ms) or self.download_time_ms < 0:
            raise ValueError("Invalid download duration.")
