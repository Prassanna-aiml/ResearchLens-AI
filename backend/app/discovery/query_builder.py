import re
import unicodedata
from typing import ClassVar

from app.models.discovery import (
    ResearchSearchField,
    ResearchSearchMode,
    ResearchSearchRequest,
)


class ResearchQueryError(ValueError):
    """Raised when research search syntax is unsupported."""


class ArxivQueryBuilder:
    FIELD_PREFIXES: ClassVar[dict[ResearchSearchField, str]] = {
        ResearchSearchField.ALL: "all",
        ResearchSearchField.TITLE: "ti",
        ResearchSearchField.AUTHOR: "au",
        ResearchSearchField.ABSTRACT: "abs",
    }

    CATEGORY_PATTERN = re.compile(
        r"[A-Za-z][A-Za-z0-9-]*"
        r"(?:\.[A-Za-z][A-Za-z0-9-]*)?"
    )

    UNSUPPORTED_CHARACTERS = frozenset('"\\:*?()[]{}')

    MAX_KEYWORDS = 30

    @classmethod
    def normalize_search_text(cls, query: str) -> str:
        normalized = unicodedata.normalize(
            "NFKC",
            query,
        )

        if any(
            unicodedata.category(character).startswith("C") and not character.isspace()
            for character in normalized
        ):
            raise ResearchQueryError("Unsupported control character in search query.")

        normalized = " ".join(normalized.split())

        if not normalized:
            raise ResearchQueryError("Search query cannot be blank.")

        if len(normalized) > 500:
            raise ResearchQueryError("Search query exceeds the length limit.")

        if any(character in cls.UNSUPPORTED_CHARACTERS for character in normalized):
            raise ResearchQueryError(
                "Unsupported search syntax. Use plain research keywords."
            )

        return normalized

    @classmethod
    def validate_category(cls, category: str) -> str:
        if not cls.CATEGORY_PATTERN.fullmatch(category):
            raise ResearchQueryError("Invalid arXiv category syntax.")

        return category

    @classmethod
    def build_search_query(
        cls,
        request: ResearchSearchRequest,
    ) -> str:
        query = cls.normalize_search_text(request.query)

        prefix = cls.FIELD_PREFIXES[request.search_field]

        if request.search_mode == ResearchSearchMode.PHRASE:
            expression = f'{prefix}:"{query}"'

        else:
            keywords = query.split()

            if len(keywords) > cls.MAX_KEYWORDS:
                raise ResearchQueryError("Too many research keywords.")

            keywords = list(dict.fromkeys(keywords))

            expression = " AND ".join(f'{prefix}:"{keyword}"' for keyword in keywords)

        if request.categories:
            category_expression = " OR ".join(
                f"cat:{cls.validate_category(category)}"
                for category in request.categories
            )

            expression += f" AND ({category_expression})"

        return expression

    @classmethod
    def build_params(
        cls,
        request: ResearchSearchRequest,
    ) -> dict[str, str | int]:
        return {
            "search_query": cls.build_search_query(request),
            "start": request.start,
            "max_results": request.max_results,
            "sortBy": request.sort_by.value,
            "sortOrder": request.sort_order.value,
        }
