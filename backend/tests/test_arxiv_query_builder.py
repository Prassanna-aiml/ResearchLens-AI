import pytest

from app.discovery.query_builder import (
    ArxivQueryBuilder,
    ResearchQueryError,
)
from app.models.discovery import ResearchSearchRequest


def build(query="attention", **kwargs):
    request = ResearchSearchRequest(
        query=query,
        **kwargs,
    )

    return ArxivQueryBuilder.build_search_query(request)


def test_default_keyword_search():
    assert build() == 'all:"attention"'


def test_multiple_keywords():
    assert build("efficient attention") == ('all:"efficient" AND all:"attention"')


def test_phrase_search():
    assert (
        build(
            "efficient attention",
            search_mode="phrase",
        )
        == 'all:"efficient attention"'
    )


@pytest.mark.parametrize(
    ("field", "prefix"),
    [
        ("all", "all"),
        ("title", "ti"),
        ("author", "au"),
        ("abstract", "abs"),
    ],
)
def test_search_fields(field, prefix):
    assert (
        build(
            search_field=field,
        )
        == f'{prefix}:"attention"'
    )


def test_whitespace_normalization():
    assert build("  efficient \n attention  ") == 'all:"efficient" AND all:"attention"'


def test_unicode_normalization():
    assert build("Ａttention") == 'all:"Attention"'


def test_unicode_research_terms():
    assert build("métodos") == 'all:"métodos"'


def test_duplicate_keywords():
    assert (
        build("attention attention transformer")
        == 'all:"attention" AND all:"transformer"'
    )


def test_single_category():
    assert (
        build(
            categories=["cs.CL"],
        )
        == 'all:"attention" AND (cat:cs.CL)'
    )


def test_multiple_categories():
    assert build(
        categories=["cs.CL", "cs.LG"],
    ) == ('all:"attention" AND (cat:cs.CL OR cat:cs.LG)')


def test_duplicate_categories():
    assert (
        build(
            categories=["cs.CL", "cs.CL"],
        )
        == 'all:"attention" AND (cat:cs.CL)'
    )


@pytest.mark.parametrize(
    "category",
    [
        "cs.CL",
        "cs.LG",
        "stat.ML",
        "math.OC",
        "hep-th",
        "quant-ph",
        "astro-ph.CO",
    ],
)
def test_valid_category_syntax(category):
    assert ArxivQueryBuilder.validate_category(category) == category


@pytest.mark.parametrize(
    "category",
    [
        "cs.CL OR all:attention",
        "cs.CL)",
        "cat:cs.CL",
        "cs.*",
        "../cs.CL",
        "123",
        "cs.CL;test",
        "cs..CL",
    ],
)
def test_invalid_category_syntax(category):
    with pytest.raises(ResearchQueryError):
        build(categories=[category])


@pytest.mark.parametrize(
    "query",
    [
        'attention" OR "transformer',
        "all:attention",
        "attention*",
        "attention?",
        "(attention)",
        "[attention]",
        "{attention}",
        "attention\\transformer",
        "attention\x00",
        "attention\u200b",
        "attention：transformer",
    ],
)
def test_unsupported_query_syntax(query):
    with pytest.raises(ResearchQueryError):
        build(query)


def test_boolean_words_remain_search_terms():
    assert build("attention OR transformer") == (
        'all:"attention" AND all:"OR" AND all:"transformer"'
    )


def test_maximum_keyword_count():
    query = " ".join(f"word{i}" for i in range(30))

    result = build(query)

    assert result.count(" AND ") == 29


def test_excessive_keyword_count():
    query = " ".join(f"word{i}" for i in range(31))

    with pytest.raises(
        ResearchQueryError,
        match="Too many",
    ):
        build(query)


def test_phrase_not_subject_to_keyword_limit():
    query = " ".join(f"word{i}" for i in range(31))

    assert (
        build(
            query,
            search_mode="phrase",
        )
        == f'all:"{query}"'
    )


@pytest.mark.parametrize(
    "query",
    ["", " ", "\n\t"],
)
def test_blank_normalized_query(query):
    with pytest.raises(ResearchQueryError):
        ArxivQueryBuilder.normalize_search_text(query)


def test_excessive_normalized_query_length():
    with pytest.raises(ResearchQueryError):
        ArxivQueryBuilder.normalize_search_text("a" * 501)


def test_default_http_parameters():
    request = ResearchSearchRequest(
        query="attention",
    )

    assert ArxivQueryBuilder.build_params(request) == {
        "search_query": 'all:"attention"',
        "start": 0,
        "max_results": 10,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }


def test_custom_http_parameters():
    request = ResearchSearchRequest(
        query="transformer",
        search_field="title",
        start=20,
        max_results=20,
        sort_by="submittedDate",
        sort_order="ascending",
    )

    assert ArxivQueryBuilder.build_params(request) == {
        "search_query": 'ti:"transformer"',
        "start": 20,
        "max_results": 20,
        "sortBy": "submittedDate",
        "sortOrder": "ascending",
    }


def test_updated_date_sorting():
    request = ResearchSearchRequest(
        query="attention",
        sort_by="lastUpdatedDate",
    )

    params = ArxivQueryBuilder.build_params(request)

    assert params["sortBy"] == "lastUpdatedDate"


def test_request_is_not_modified():
    request = ResearchSearchRequest(
        query="attention transformer",
        categories=["cs.CL"],
    )

    original = request.model_dump()

    ArxivQueryBuilder.build_params(request)

    assert request.model_dump() == original


def test_invalid_search_mode():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ResearchSearchRequest(
            query="attention",
            search_mode="unknown",
        )
