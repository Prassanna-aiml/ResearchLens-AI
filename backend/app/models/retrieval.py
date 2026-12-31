from pydantic import BaseModel, Field, field_validator

from app.core.config import settings
from app.models.section import SectionMetadata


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


class RetrievalProvenance(BaseModel):
    """Ranking information from individual retrieval stages."""

    dense_rank: int | None = Field(default=None, ge=1)
    dense_score: float | None = Field(default=None, ge=-1, le=1)

    sparse_rank: int | None = Field(default=None, ge=1)
    sparse_score: float | None = None

    fused_rank: int | None = Field(default=None, ge=1)
    rrf_score: float | None = Field(default=None, gt=0)

    reranked_rank: int | None = Field(default=None, ge=1)
    reranker_score: float | None = Field(
        default=None,
        allow_inf_nan=False,
    )


class RetrievedChunk(BaseModel):
    section: SectionMetadata | None = None
    point_id: str
    chunk_id: str
    document_id: str
    filename: str

    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)

    text: str
    score: float
    citation: str
    provenance: RetrievalProvenance | None = None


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


class HybridSearchRequest(SearchRequest):
    """Request for combined dense and sparse retrieval."""

    dense_top_k: int = Field(
        default=settings.RETRIEVAL_TOP_K,
        ge=1,
        le=settings.RETRIEVAL_MAX_TOP_K,
    )

    sparse_top_k: int = Field(
        default=settings.RETRIEVAL_TOP_K,
        ge=1,
        le=settings.RETRIEVAL_MAX_TOP_K,
    )


class HybridCandidate(BaseModel):
    """Unique evidence candidate with retrieval provenance."""

    chunk: RetrievedChunk

    dense_rank: int | None = Field(
        default=None,
        ge=1,
    )

    dense_score: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
    )

    sparse_rank: int | None = Field(
        default=None,
        ge=1,
    )

    sparse_score: float | None = None


class HybridSearchResponse(BaseModel):
    """Combined candidate pool before rank fusion."""

    query: str

    top_k: int = Field(ge=1)

    dense_top_k: int = Field(ge=1)

    sparse_top_k: int = Field(ge=1)

    dense_results: int = Field(ge=0)

    sparse_results: int = Field(ge=0)

    total_candidates: int = Field(ge=0)

    duplicate_candidates: int = Field(ge=0)

    dense_time_ms: float = Field(ge=0)

    sparse_time_ms: float = Field(ge=0)

    retrieval_time_ms: float = Field(ge=0)

    retrieval_method: str = "hybrid"

    candidates: list[HybridCandidate] = Field(
        default_factory=list,
    )


class FusedSearchRequest(HybridSearchRequest):
    """Request for hybrid retrieval followed by rank fusion."""

    rrf_k: int = Field(
        default=settings.RRF_K,
        ge=1,
    )


class FusedCandidate(HybridCandidate):
    """Evidence candidate with reciprocal rank fusion scores."""

    dense_contribution: float = Field(ge=0)

    sparse_contribution: float = Field(ge=0)

    rrf_score: float = Field(gt=0)

    fused_rank: int = Field(ge=1)


class FusedSearchResponse(BaseModel):
    """Ranked evidence returned after reciprocal rank fusion."""

    query: str

    top_k: int = Field(ge=1)

    rrf_k: int = Field(ge=1)

    dense_results: int = Field(ge=0)

    sparse_results: int = Field(ge=0)

    total_candidates: int = Field(ge=0)

    duplicate_candidates: int = Field(ge=0)

    total_results: int = Field(ge=0)

    dense_time_ms: float = Field(ge=0)

    sparse_time_ms: float = Field(ge=0)

    hybrid_time_ms: float = Field(ge=0)

    fusion_time_ms: float = Field(ge=0)

    retrieval_time_ms: float = Field(ge=0)

    retrieval_method: str = "hybrid_rrf"

    results: list[FusedCandidate] = Field(
        default_factory=list,
    )


class RerankedSearchRequest(FusedSearchRequest):
    """Request for hybrid retrieval and neural reranking."""

    candidate_top_k: int = Field(
        default=settings.RERANKER_CANDIDATE_TOP_K,
        ge=1,
        le=settings.RETRIEVAL_MAX_TOP_K,
    )

    @field_validator("candidate_top_k")
    @classmethod
    def validate_candidate_top_k(cls, value, info):
        top_k = info.data.get(
            "top_k",
            settings.RETRIEVAL_TOP_K,
        )

        if value < top_k:
            raise ValueError(
                "candidate_top_k must be greater than "
                "or equal to top_k."
            )

        return value


class RerankedCandidate(FusedCandidate):
    """Evidence candidate with neural relevance metadata."""

    reranker_score: float = Field(
        allow_inf_nan=False,
    )

    reranked_rank: int = Field(ge=1)


class RerankedSearchResponse(BaseModel):
    """Final evidence after cross-encoder reranking."""

    query: str

    top_k: int = Field(ge=1)

    candidate_top_k: int = Field(ge=1)

    rrf_k: int = Field(ge=1)

    dense_results: int = Field(ge=0)

    sparse_results: int = Field(ge=0)

    total_candidates: int = Field(ge=0)

    duplicate_candidates: int = Field(ge=0)

    reranked_candidates: int = Field(ge=0)

    total_results: int = Field(ge=0)

    dense_time_ms: float = Field(ge=0)

    sparse_time_ms: float = Field(ge=0)

    hybrid_time_ms: float = Field(ge=0)

    fusion_time_ms: float = Field(ge=0)

    fused_retrieval_time_ms: float = Field(ge=0)

    reranking_time_ms: float = Field(ge=0)

    retrieval_time_ms: float = Field(ge=0)

    reranker_model: str

    retrieval_method: str = "hybrid_rrf_cross_encoder"

    results: list[RerankedCandidate] = Field(
        default_factory=list,
    )
