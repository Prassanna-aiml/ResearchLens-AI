from dataclasses import FrozenInstanceError, replace
from hashlib import sha256

import pytest

from app.discovery.downloaded_pdf import DownloadedPDF


@pytest.fixture
def downloaded():
    content = b"%PDF-1.7\nexample"

    return DownloadedPDF(
        arxiv_id="1706.03762v7",
        filename="1706.03762v7.pdf",
        source_url=("https://arxiv.org/pdf/1706.03762v7"),
        content=content,
        size_bytes=len(content),
        content_sha256=sha256(content).hexdigest(),
        page_count=1,
        download_time_ms=100.0,
    )


def test_valid_model(downloaded):
    assert downloaded.page_count == 1
    assert downloaded.size_bytes == len(downloaded.content)


def test_immutable_model(downloaded):
    with pytest.raises(FrozenInstanceError):
        downloaded.filename = "modified.pdf"


@pytest.mark.parametrize(
    "overrides",
    [
        {"arxiv_id": " 1706.03762v7 "},
        {"filename": "../secret.pdf"},
        {"source_url": "https://evil.example"},
        {"content": b"invalid"},
        {"size_bytes": 0},
        {"content_sha256": "0" * 64},
        {"page_count": 0},
        {"download_time_ms": -1},
        {"download_time_ms": float("nan")},
        {"download_time_ms": float("inf")},
    ],
)
def test_invalid_metadata(downloaded, overrides):
    with pytest.raises(ValueError):
        replace(downloaded, **overrides)


def test_invalid_content_type(downloaded):
    with pytest.raises(
        TypeError,
        match="Expected immutable PDF bytes",
    ):
        replace(
            downloaded,
            content=bytearray(b"%PDF-"),
        )
