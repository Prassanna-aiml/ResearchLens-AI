from datetime import datetime
from enum import Enum

from pydantic import (
    BaseModel,
    Field,
    HttpUrl,
    computed_field,
    field_validator,
    model_validator,
)


class ResearchSearchField(str, Enum):
    ALL = "all"
    TITLE = "title"
    AUTHOR = "author"
    ABSTRACT = "abstract"


class ResearchSearchMode(str, Enum):
    KEYWORDS = "keywords"
    PHRASE = "phrase"


class ResearchSortBy(str, Enum):
    RELEVANCE = "relevance"
    SUBMITTED_DATE = "submittedDate"
    UPDATED_DATE = "lastUpdatedDate"


class ResearchSortOrder(str, Enum):
    ASCENDING = "ascending"
    DESCENDING = "descending"


class ResearchSearchRequest(BaseModel):
    search_mode: ResearchSearchMode = ResearchSearchMode.KEYWORDS

    query: str = Field(min_length=1, max_length=500)

    search_field: ResearchSearchField = ResearchSearchField.ALL

    categories: list[str] = Field(
        default_factory=list,
        max_length=10,
    )

    start: int = Field(default=0, ge=0, le=1000)

    max_results: int = Field(default=10, ge=1, le=50)

    sort_by: ResearchSortBy = ResearchSortBy.RELEVANCE

    sort_order: ResearchSortOrder = ResearchSortOrder.DESCENDING

    @field_validator("query", mode="before")
    @classmethod
    def normalize_query(cls, value):
        if isinstance(value, str):
            return " ".join(value.split())
        return value

    @field_validator("categories")
    @classmethod
    def normalize_categories(
        cls,
        values: list[str],
    ) -> list[str]:
        normalized = []

        for value in values:
            category = value.strip()

            if not category:
                raise ValueError("Research categories cannot be blank.")

            if len(category) > 40:
                raise ValueError("Research category is too long.")

            if category not in normalized:
                normalized.append(category)

        return normalized


class ResearchAuthor(BaseModel):
    name: str = Field(min_length=1, max_length=500)

    affiliations: list[str] = Field(default_factory=list)


class ResearchPaper(BaseModel):
    arxiv_id: str = Field(min_length=1, max_length=100)

    title: str = Field(min_length=1)

    abstract: str = Field(min_length=1)

    authors: list[ResearchAuthor] = Field(min_length=1)

    published_at: datetime

    updated_at: datetime

    categories: list[str] = Field(default_factory=list)

    primary_category: str | None = None

    abstract_url: HttpUrl

    pdf_url: HttpUrl

    doi: str | None = None

    journal_reference: str | None = None

    comment: str | None = None

    @field_validator("title", "abstract", mode="before")
    @classmethod
    def normalize_text(cls, value):
        if isinstance(value, str):
            return " ".join(value.split())
        return value

    @model_validator(mode="after")
    def validate_dates(self):
        if self.published_at.utcoffset() is None or self.updated_at.utcoffset() is None:
            raise ValueError("Research timestamps must be timezone-aware.")

        if self.updated_at < self.published_at:
            raise ValueError("Updated date cannot precede publication date.")

        return self


class ResearchSearchResponse(BaseModel):
    query: str

    total_results: int = Field(ge=0)

    start: int = Field(ge=0)

    max_results: int = Field(ge=1, le=50)

    returned_results: int = Field(ge=0)

    papers: list[ResearchPaper] = Field(
        default_factory=list,
    )

    search_time_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    cached: bool = False

    @model_validator(mode="after")
    def validate_result_counts(self):
        if self.returned_results != len(self.papers):
            raise ValueError("Returned result count does not match papers.")

        if self.returned_results > self.max_results:
            raise ValueError("Returned results exceed the requested limit.")

        if self.returned_results > self.total_results:
            raise ValueError("Returned results exceed total results.")

        identifiers = [paper.arxiv_id for paper in self.papers]

        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Duplicate research paper identifiers.")

        return self

    @computed_field
    @property
    def has_more(self) -> bool:
        return (
            self.returned_results > 0
            and self.start + self.returned_results < self.total_results
        )
