from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from app.models.discovery import (
    ResearchAuthor,
    ResearchPaper,
    ResearchSearchField,
    ResearchSearchRequest,
    ResearchSearchResponse,
    ResearchSortBy,
    ResearchSortOrder,
)


@pytest.fixture
def paper():
    return ResearchPaper(
        arxiv_id="1706.03762v7",
        title="Attention Is All You Need",
        abstract="A research paper about attention.",
        authors=[
            ResearchAuthor(name="Ashish Vaswani"),
        ],
        published_at=datetime(2017, 6, 12, tzinfo=UTC),
        updated_at=datetime(2023, 8, 2, tzinfo=UTC),
        categories=["cs.CL", "cs.LG"],
        primary_category="cs.CL",
        abstract_url=("https://arxiv.org/abs/1706.03762v7"),
        pdf_url=("https://arxiv.org/pdf/1706.03762v7"),
    )


def make_response(papers, **overrides):
    values = {
        "query": "transformer",
        "total_results": 100,
        "start": 0,
        "max_results": 10,
        "returned_results": len(papers),
        "papers": papers,
        "search_time_ms": 100.0,
    }

    values.update(overrides)

    return ResearchSearchResponse(**values)


def test_request_defaults():
    request = ResearchSearchRequest(query="transformer")

    assert request.start == 0
    assert request.max_results == 10
    assert request.categories == []
    assert request.search_field == ResearchSearchField.ALL
    assert request.sort_by == ResearchSortBy.RELEVANCE
    assert request.sort_order == ResearchSortOrder.DESCENDING


def test_query_normalization():
    request = ResearchSearchRequest(query="  efficient \n attention   mechanisms ")

    assert request.query == "efficient attention mechanisms"


@pytest.mark.parametrize("query", ["", " ", "\n\t", "a" * 501])
def test_invalid_query(query):
    with pytest.raises(ValidationError):
        ResearchSearchRequest(query=query)


@pytest.mark.parametrize("start", [-1, 1001])
def test_invalid_start(start):
    with pytest.raises(ValidationError):
        ResearchSearchRequest(query="attention", start=start)


@pytest.mark.parametrize("max_results", [0, 51, -1])
def test_invalid_page_size(max_results):
    with pytest.raises(ValidationError):
        ResearchSearchRequest(
            query="attention",
            max_results=max_results,
        )


@pytest.mark.parametrize(
    "field",
    ["all", "title", "author", "abstract"],
)
def test_supported_search_fields(field):
    request = ResearchSearchRequest(
        query="attention",
        search_field=field,
    )

    assert request.search_field.value == field


def test_invalid_search_field():
    with pytest.raises(ValidationError):
        ResearchSearchRequest(
            query="attention",
            search_field="unknown",
        )


def test_category_normalization():
    request = ResearchSearchRequest(
        query="attention",
        categories=[" cs.CL ", "cs.LG", "cs.CL"],
    )

    assert request.categories == ["cs.CL", "cs.LG"]


@pytest.mark.parametrize(
    "categories",
    [
        [""],
        ["  "],
        ["a" * 41],
        [f"category{i}" for i in range(11)],
    ],
)
def test_invalid_categories(categories):
    with pytest.raises(ValidationError):
        ResearchSearchRequest(
            query="attention",
            categories=categories,
        )


def test_category_defaults_are_independent():
    first = ResearchSearchRequest(query="attention")
    second = ResearchSearchRequest(query="transformer")

    first.categories.append("cs.CL")

    assert second.categories == []


def test_paper_metadata(paper):
    assert paper.arxiv_id == "1706.03762v7"
    assert len(paper.authors) == 1
    assert paper.primary_category == "cs.CL"


def test_paper_text_normalization(paper):
    values = paper.model_dump()
    values["title"] = " Attention \n Is All You Need "
    values["abstract"] = " A   research \n paper "

    result = ResearchPaper.model_validate(values)

    assert result.title == "Attention Is All You Need"
    assert result.abstract == "A research paper"


def test_invalid_paper_dates(paper):
    values = paper.model_dump()
    values["updated_at"] = datetime(2010, 1, 1, tzinfo=UTC)

    with pytest.raises(ValidationError):
        ResearchPaper.model_validate(values)


def test_naive_timestamp_rejected(paper):
    values = paper.model_dump()
    values["published_at"] = datetime(2017, 6, 12)

    with pytest.raises(ValidationError):
        ResearchPaper.model_validate(values)


def test_paper_requires_authors(paper):
    values = paper.model_dump()
    values["authors"] = []

    with pytest.raises(ValidationError):
        ResearchPaper.model_validate(values)


def test_response_counts(paper):
    response = make_response([paper])

    assert response.returned_results == 1
    assert response.total_results == 100
    assert response.cached is False
    assert response.has_more is True


def test_empty_response():
    response = make_response([], total_results=0)

    assert response.returned_results == 0
    assert response.has_more is False


def test_last_page(paper):
    response = make_response(
        [paper],
        start=99,
    )

    assert response.has_more is False


def test_count_mismatch(paper):
    with pytest.raises(ValidationError):
        make_response(
            [paper],
            returned_results=2,
        )


def test_duplicate_papers(paper):
    with pytest.raises(ValidationError):
        make_response([paper, paper])


def test_exceeds_requested_limit(paper):
    second = paper.model_copy(update={"arxiv_id": "2103.00112v3"})

    with pytest.raises(ValidationError):
        make_response(
            [paper, second],
            max_results=1,
        )


def test_exceeds_total_results(paper):
    with pytest.raises(ValidationError):
        make_response(
            [paper],
            total_results=0,
        )


@pytest.mark.parametrize(
    "latency",
    [-1, float("nan"), float("inf")],
)
def test_invalid_latency(latency):
    with pytest.raises(ValidationError):
        make_response(
            [],
            search_time_ms=latency,
        )


def test_cached_response(paper):
    response = make_response(
        [paper],
        cached=True,
    )

    assert response.cached is True
