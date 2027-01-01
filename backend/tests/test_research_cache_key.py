import re

import pytest

from app.discovery.cache_key import ResearchCacheKey
from app.discovery.query_builder import ResearchQueryError
from app.models.discovery import ResearchSearchRequest


def test_deterministic_key():
    first = ResearchSearchRequest(query="attention")
    second = ResearchSearchRequest(query="attention")

    assert ResearchCacheKey.build(first) == ResearchCacheKey.build(second)


def test_sha256_format():
    key = ResearchCacheKey.build(ResearchSearchRequest(query="attention"))

    assert re.fullmatch(r"[a-f0-9]{64}", key)


def test_normalized_whitespace():
    first = ResearchSearchRequest(query="efficient attention")

    second = ResearchSearchRequest(query="  efficient   attention  ")

    assert ResearchCacheKey.build(first) == ResearchCacheKey.build(second)


@pytest.mark.parametrize(
    "overrides",
    [
        {"query": "transformer"},
        {"search_field": "title"},
        {"search_mode": "phrase"},
        {"categories": ["cs.CL"]},
        {"start": 10},
        {"max_results": 5},
        {"sort_by": "submittedDate"},
        {"sort_order": "ascending"},
    ],
)
def test_distinct_search_parameters(overrides):
    original = ResearchSearchRequest(query="efficient attention")

    changed = ResearchSearchRequest(
        **{
            "query": "efficient attention",
            **overrides,
        }
    )

    assert ResearchCacheKey.build(original) != ResearchCacheKey.build(changed)


def test_invalid_query_rejected():
    request = ResearchSearchRequest(query="all:attention")

    with pytest.raises(ResearchQueryError):
        ResearchCacheKey.build(request)


def test_request_not_modified():
    request = ResearchSearchRequest(
        query="efficient attention",
        categories=["cs.CL", "cs.LG"],
    )

    before = request.model_dump()

    ResearchCacheKey.build(request)

    assert request.model_dump() == before
