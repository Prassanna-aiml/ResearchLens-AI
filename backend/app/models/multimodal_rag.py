from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.models.rag import RAGRequest, RetrievalStrategy
from app.models.retrieval import SearchResponse
from app.models.visual import VisualAsset, VisualType
from app.models.visual_retrieval import VisualParentHit

VisualRetrievalStrategy = Literal[
    "dense",
    "bm25",
    "hybrid_rrf",
]


class MultimodalRAGRequest(RAGRequest):
    retrieval_strategy: RetrievalStrategy = "reranked"

    include_visuals: bool = True

    visual_strategy: VisualRetrievalStrategy = "dense"

    visual_top_k: int = Field(
        default=3,
        ge=1,
        le=10,
    )

    visual_candidate_top_k: int = Field(
        default=40,
        ge=1,
        le=200,
    )

    visual_score_threshold: float = Field(
        default=0.3,
        ge=-1,
        le=1,
    )

    visual_types: list[VisualType] = Field(
        default_factory=list,
    )

    @model_validator(mode="after")
    def validate_visual_configuration(
        self,
    ) -> "MultimodalRAGRequest":

        if any(
            not value.strip()
            for value in self.document_ids
        ):
            raise ValueError(
                "Document IDs cannot be blank."
            )

        if self.visual_candidate_top_k < self.visual_top_k:
            raise ValueError(
                "Visual candidate pool must be at least "
                "visual_top_k."
            )

        return self


class VisualEvidenceHit(BaseModel):
    asset: VisualAsset

    strategy: VisualRetrievalStrategy

    rank: int = Field(ge=1)

    score: float | None = Field(
        allow_inf_nan=False,
    )

    exact_reference: bool = False

    dense_hit: VisualParentHit | None = None

    sparse_hit: VisualParentHit | None = None

    rrf_score: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def validate_evidence(
        self,
    ) -> "VisualEvidenceHit":

        for hit in (
            self.dense_hit,
            self.sparse_hit,
        ):
            if hit is not None and hit.asset != self.asset:
                raise ValueError(
                    "Visual evidence metadata mismatch."
                )

        if self.exact_reference:
            if (
                self.score is not None
                or self.dense_hit is not None
                or self.sparse_hit is not None
                or self.rrf_score is not None
            ):
                raise ValueError(
                    "Exact references cannot contain fabricated scores."
                )
            return self

        if self.score is None:
            raise ValueError(
                "Ranked visual evidence requires a score."
            )

        if self.strategy == "dense":
            if (
                self.dense_hit is None
                or self.sparse_hit is not None
                or self.rrf_score is not None
                or self.score != self.dense_hit.score
            ):
                raise ValueError(
                    "Invalid dense evidence provenance."
                )

        elif self.strategy == "bm25":
            if (
                self.sparse_hit is None
                or self.dense_hit is not None
                or self.rrf_score is not None
                or self.score != self.sparse_hit.score
            ):
                raise ValueError(
                    "Invalid BM25 evidence provenance."
                )

        else:
            if (
                self.dense_hit is None
                and self.sparse_hit is None
            ):
                raise ValueError(
                    "Hybrid evidence requires retrieval hits."
                )

            if (
                self.rrf_score is None
                or self.score != self.rrf_score
            ):
                raise ValueError(
                    "Invalid hybrid evidence score."
                )

        return self


class VisualEvidenceResponse(BaseModel):
    query: str

    strategy: VisualRetrievalStrategy

    top_k: int = Field(ge=1)

    total_candidates: int = Field(ge=0)

    total_results: int = Field(ge=0)

    retrieval_time_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    results: list[VisualEvidenceHit] = Field(
        default_factory=list,
    )

    @model_validator(mode="after")
    def validate_results(
        self,
    ) -> "VisualEvidenceResponse":

        if self.total_results != len(self.results):
            raise ValueError(
                "Visual evidence count mismatch."
            )

        if self.total_results > min(
            self.top_k,
            self.total_candidates,
        ):
            raise ValueError(
                "Visual evidence limit exceeded."
            )

        ids = [
            hit.asset.asset_id
            for hit in self.results
        ]

        if len(ids) != len(set(ids)):
            raise ValueError(
                "Duplicate visual evidence."
            )

        if [
            hit.rank for hit in self.results
        ] != list(range(1, len(ids) + 1)):
            raise ValueError(
                "Invalid visual evidence ranking."
            )

        if any(
            hit.strategy != self.strategy
            for hit in self.results
        ):
            raise ValueError(
                "Visual strategy mismatch."
            )

        return self


class MultimodalRetrievalResponse(BaseModel):
    query: str

    document_ids: list[str] = Field(
        default_factory=list,
    )

    text_strategy: RetrievalStrategy

    visual_strategy: VisualRetrievalStrategy

    visual_enabled: bool

    text_response: SearchResponse

    visual_response: VisualEvidenceResponse | None = None

    retrieval_time_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    @property
    def total_text_results(self) -> int:
        return len(self.text_response.results)

    @property
    def total_visual_results(self) -> int:
        if self.visual_response is None:
            return 0

        return self.visual_response.total_results

    @model_validator(mode="after")
    def validate_response(
        self,
    ) -> "MultimodalRetrievalResponse":

        if self.text_response.query != self.query:
            raise ValueError(
                "Text response query mismatch."
            )

        if self.text_response.total_results != len(
            self.text_response.results
        ):
            raise ValueError(
                "Text result count mismatch."
            )

        if self.visual_enabled != (
            self.visual_response is not None
        ):
            raise ValueError(
                "Visual response configuration mismatch."
            )

        allowed_ids = set(self.document_ids)

        for chunk in self.text_response.results:
            if (
                allowed_ids
                and chunk.document_id not in allowed_ids
            ):
                raise ValueError(
                    "Text evidence escaped document scope."
                )

        if self.visual_response is not None:
            if self.visual_response.query != self.query:
                raise ValueError(
                    "Visual response query mismatch."
                )

            if (
                self.visual_response.strategy
                != self.visual_strategy
            ):
                raise ValueError(
                    "Visual response strategy mismatch."
                )

            for hit in self.visual_response.results:
                if (
                    allowed_ids
                    and hit.asset.document_id
                    not in allowed_ids
                ):
                    raise ValueError(
                        "Visual evidence escaped document scope."
                    )

        return self
