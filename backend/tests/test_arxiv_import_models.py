import pytest
from pydantic import ValidationError

from app.models.arxiv_import import ArxivImportRequest
from app.models.discovery import ResearchSearchResponse


@pytest.mark.parametrize(
    "identifier",
    [
        "1706.03762v7",
        "arXiv:1706.03762v7",
        "https://arxiv.org/abs/1706.03762v7",
        "https://arxiv.org/pdf/1706.03762v7",
        "https://arxiv.org/pdf/1706.03762v7.pdf",
        "  1706.03762v7  ",
    ],
)
def test_identifier_normalization(identifier):
    request = ArxivImportRequest(
        identifier=identifier,
    )

    assert request.identifier == "1706.03762v7"


def test_legacy_identifier():
    request = ArxivImportRequest(
        identifier="hep-th/9901001",
    )

    assert request.identifier == "hep-th/9901001"


@pytest.mark.parametrize(
    "identifier",
    [
        "",
        "   ",
        "invalid",
        "1706.03762v0",
        "1713.03762",
        "https://example.com/pdf/1706.03762",
        "https://arxiv.org.evil.com/pdf/1706.03762",
        "https://arxiv.org/pdf/1706.03762?redirect=true",
        "file:///etc/passwd",
        "../1706.03762",
        "x" * 257,
    ],
)
def test_invalid_identifier(identifier):
    with pytest.raises(ValidationError):
        ArxivImportRequest(
            identifier=identifier,
        )


def test_identifier_required():
    with pytest.raises(ValidationError):
        ArxivImportRequest.model_validate({})


def test_visuals_enabled_by_default():
    request = ArxivImportRequest(
        identifier="1706.03762v7",
    )

    assert request.include_visuals is True


def test_visuals_can_be_disabled():
    request = ArxivImportRequest(
        identifier="1706.03762v7",
        include_visuals=False,
    )

    assert request.include_visuals is False


def test_pagination_field_serialized():
    response = ResearchSearchResponse(
        query="transformer",
        total_results=0,
        start=0,
        max_results=10,
        returned_results=0,
        papers=[],
        search_time_ms=0.0,
    )

    assert response.has_more is False
    assert response.model_dump()["has_more"] is False
    assert '"has_more":false' in response.model_dump_json()
