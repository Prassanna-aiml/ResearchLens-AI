from typing import Literal

from pydantic import BaseModel, Field

from app.models.retrieval import (
    RetrievalProvenance,
    SearchRequest,
)
from app.models.section import SectionMetadata

RetrievalStrategy = Literal[
    "semantic",
    "hybrid_rrf",
    "reranked",
]


class RAGRequest(SearchRequest):
    retrieval_strategy: RetrievalStrategy = "semantic"


class RAGSource(BaseModel):
    section: SectionMetadata | None = None
    source_id: int = Field(ge=1)
    chunk_id: str
    document_id: str
    filename: str
    page_number: int = Field(ge=1)
    text: str
    score: float
    citation: str
    provenance: RetrievalProvenance | None = None


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class LLMResult(BaseModel):
    text: str
    model: str
    generation_time_ms: float

    usage: TokenUsage = Field(default_factory=TokenUsage)


class RAGResponse(BaseModel):
    exchange_id: str | None = None
    retrieval_strategy: RetrievalStrategy = "semantic"

    question: str
    answer: str
    model: str

    status: Literal[
        "answered",
        "insufficient_evidence",
        "invalid_citations",
    ]

    sources: list[RAGSource] = Field(default_factory=list)

    retrieved_chunks: int = 0
    used_chunks: int = 0

    retrieval_time_ms: float = 0
    generation_time_ms: float = 0
    total_time_ms: float = 0

    usage: TokenUsage = Field(default_factory=TokenUsage)
