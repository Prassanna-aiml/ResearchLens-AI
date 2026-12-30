from pydantic import BaseModel, Field, field_validator

from app.core.config import settings


class SearchRequest(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=2000,
    )

    document_ids: list[str] = Field(
        default_factory=list,
        max_length=100,
    )

    top_k: int = Field(
        default=settings.RETRIEVAL_TOP_K,
        ge=1,
        le=settings.RETRIEVAL_MAX_TOP_K,
    )

    score_threshold: float = Field(
        default=settings.RETRIEVAL_SCORE_THRESHOLD,
        ge=-1.0,
        le=1.0,
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Search query cannot be empty.")

        return value


class RetrievedChunk(BaseModel):
    point_id: str
    chunk_id: str
    document_id: str
    filename: str

    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)

    text: str
    score: float
    citation: str


class SearchResponse(BaseModel):
    query: str
    total_results: int
    top_k: int
    score_threshold: float

    retrieval_time_ms: float

    results: list[RetrievedChunk] = Field(default_factory=list)


class SparseSearchRequest(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=2000,
    )

    document_ids: list[str] = Field(
        default_factory=list,
        max_length=100,
    )

    top_k: int = Field(
        default=settings.RETRIEVAL_TOP_K,
        ge=1,
        le=settings.RETRIEVAL_MAX_TOP_K,
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Search query cannot be empty.")

        return value


class SparseSearchResponse(BaseModel):
    query: str

    total_results: int = Field(ge=0)

    top_k: int = Field(ge=1)

    corpus_size: int = Field(ge=0)

    retrieval_time_ms: float = Field(ge=0)

    retrieval_method: str = "bm25"

    results: list[RetrievedChunk] = Field(
        default_factory=list,
    )
