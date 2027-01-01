import pytest

from app.discovery.identifiers import (
    ArxivIdentifier,
    ArxivIdentifierError,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1706.03762", "1706.03762"),
        ("1706.03762v7", "1706.03762v7"),
        ("0704.0001", "0704.0001"),
        ("hep-th/9901001", "hep-th/9901001"),
        ("hep-th/9901001v2", "hep-th/9901001v2"),
        ("math.GT/0309136", "math.GT/0309136"),
        (" arXiv:1706.03762 ", "1706.03762"),
        (
            "https://arxiv.org/abs/1706.03762v7",
            "1706.03762v7",
        ),
        (
            "http://arxiv.org/abs/1706.03762",
            "1706.03762",
        ),
        (
            "https://export.arxiv.org/abs/1706.03762",
            "1706.03762",
        ),
        (
            "https://arxiv.org/pdf/1706.03762v7.pdf",
            "1706.03762v7",
        ),
        (
            "https://arxiv.org/pdf/hep-th/9901001",
            "hep-th/9901001",
        ),
    ],
)
def test_valid_identifiers(value, expected):
    assert ArxivIdentifier.normalize(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        None,
        123,
        "",
        " ",
        "a" * 101,
        "1706",
        "1713.03762",
        "1700.03762",
        "1706.03762v0",
        "1706.03762v01",
        "1706.03762v-1",
        "1706.123",
        "1706.123456",
        "hep-th/9913001",
        "../1706.03762",
        "1706.03762/../../secret",
        "1706.03762?download=true",
        "1706.03762#fragment",
        "https://evil.example/abs/1706.03762",
        "https://arxiv.org.evil.example/abs/1706.03762",
        "https://arxiv.org@evil.example/abs/1706.03762",
        "https://user@arxiv.org/abs/1706.03762",
        "https://arxiv.org:443/abs/1706.03762",
        "ftp://arxiv.org/abs/1706.03762",
        "file:///etc/passwd",
        "https://127.0.0.1/abs/1706.03762",
        "https://arxiv.org/other/1706.03762",
        "https://arxiv.org/abs/1706.03762?x=1",
        "https://arxiv.org/abs/1706.03762#x",
        "https://arxiv.org/abs/%31%37%30%36.03762",
        "https://[invalid/abs/1706.03762",
    ],
)
def test_invalid_identifiers(value):
    with pytest.raises(ArxivIdentifierError):
        ArxivIdentifier.normalize(value)


def test_abstract_url():
    assert (
        ArxivIdentifier.abstract_url("1706.03762v7")
        == "https://arxiv.org/abs/1706.03762v7"
    )


def test_pdf_url():
    assert (
        ArxivIdentifier.pdf_url("1706.03762v7") == "https://arxiv.org/pdf/1706.03762v7"
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1706.03762v7", "1706.03762"),
        ("1706.03762", "1706.03762"),
        ("hep-th/9901001v2", "hep-th/9901001"),
    ],
)
def test_base_identifier(value, expected):
    assert ArxivIdentifier.base_identifier(value) == expected
