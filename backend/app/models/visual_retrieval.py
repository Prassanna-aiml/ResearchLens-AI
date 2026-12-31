import math
from enum import Enum

from pydantic import BaseModel, Field, model_validator

from app.models.visual import VisualAsset, VisualType


class VisualRepresentationType(str, Enum):
    COMBINED = "combined"
    METADATA = "metadata"
    TABLE_CONTENT = "table_content"


class VisualRepresentation(BaseModel):
    representation_id: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    asset: VisualAsset

    representation_type: VisualRepresentationType

    segment_index: int = Field(ge=0)

    text: str = Field(min_length=1)

    token_count: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_representation(
        self,
    ) -> "VisualRepresentation":

        if not self.text.strip():
            raise ValueError(
                "Visual representation cannot be blank."
            )

        return self


class VisualRepresentationResult(BaseModel):
    document_id: str = Field(min_length=1)

    filename: str = Field(min_length=1)

    total_assets: int = Field(ge=0)

    total_representations: int = Field(ge=0)

    max_tokens: int = Field(gt=0)

    representations: list[VisualRepresentation] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_result(
        self,
    ) -> "VisualRepresentationResult":

        if self.total_representations != len(
            self.representations
        ):
            raise ValueError(
                "Representation count mismatch."
            )

        seen_ids = set()
        assets = {}
        segment_indices = {}

        for representation in self.representations:
            asset = representation.asset

            if asset.document_id != self.document_id:
                raise ValueError(
                    "Representation document ID mismatch."
                )

            if asset.filename != self.filename:
                raise ValueError(
                    "Representation filename mismatch."
                )

            if representation.token_count > self.max_tokens:
                raise ValueError(
                    "Representation exceeds token budget."
                )

            if representation.representation_id in seen_ids:
                raise ValueError(
                    "Duplicate representation ID."
                )

            seen_ids.add(
                representation.representation_id
            )

            if (
                asset.asset_id in assets
                and assets[asset.asset_id] != asset
            ):
                raise ValueError(
                    "Inconsistent parent asset metadata."
                )

            assets[asset.asset_id] = asset

            indices = segment_indices.setdefault(
                asset.asset_id,
                set(),
            )

            if representation.segment_index in indices:
                raise ValueError(
                    "Duplicate parent segment index."
                )

            indices.add(
                representation.segment_index
            )

        if len(assets) != self.total_assets:
            raise ValueError(
                "Parent asset count mismatch."
            )

        for indices in segment_indices.values():
            if indices != set(range(len(indices))):
                raise ValueError(
                    "Parent segment indices must be contiguous."
                )

        return self


class EmbeddedVisualRepresentation(
    VisualRepresentation
):
    embedding: list[float] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_embedding(
        self,
    ) -> "EmbeddedVisualRepresentation":

        if not all(
            math.isfinite(value)
            for value in self.embedding
        ):
            raise ValueError(
                "Visual embedding contains invalid values."
            )

        return self


class VisualEmbeddingResult(BaseModel):
    document_id: str = Field(min_length=1)

    filename: str = Field(min_length=1)

    model_name: str = Field(min_length=1)

    embedding_dimension: int = Field(gt=0)

    total_assets: int = Field(ge=0)

    total_embeddings: int = Field(ge=0)

    max_tokens: int = Field(gt=0)

    embeddings: list[
        EmbeddedVisualRepresentation
    ] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_result(
        self,
    ) -> "VisualEmbeddingResult":

        VisualRepresentationResult(
            document_id=self.document_id,
            filename=self.filename,
            total_assets=self.total_assets,
            total_representations=self.total_embeddings,
            max_tokens=self.max_tokens,
            representations=[
                VisualRepresentation.model_validate(
                    item.model_dump(
                        exclude={"embedding"}
                    )
                )
                for item in self.embeddings
            ],
        )

        for item in self.embeddings:
            if len(item.embedding) != (
                self.embedding_dimension
            ):
                raise ValueError(
                    "Visual embedding dimension mismatch."
                )

        return self


class VisualIndexingResult(BaseModel):
    document_id: str = Field(min_length=1)

    filename: str = Field(min_length=1)

    collection_name: str = Field(min_length=1)

    total_assets: int = Field(ge=0)

    total_indexed: int = Field(ge=0)

    stale_points_removed: int = Field(ge=0)

    embedding_dimension: int = Field(gt=0)

    indexing_time_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    status: str = "indexed"


class VisualSearchRequest(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=2000,
    )

    document_ids: list[str] = Field(
        default_factory=list,
        max_length=100,
    )

    visual_types: list[VisualType] = Field(
        default_factory=list,
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )

    candidate_top_k: int = Field(
        default=40,
        ge=1,
        le=200,
    )

    score_threshold: float = Field(
        default=0.3,
        ge=-1,
        le=1,
    )

    @model_validator(mode="after")
    def validate_request(
        self,
    ) -> "VisualSearchRequest":

        self.query = self.query.strip()

        if not self.query:
            raise ValueError(
                "Visual search query cannot be blank."
            )

        if any(
            not value.strip()
            for value in self.document_ids
        ):
            raise ValueError(
                "Document IDs cannot be blank."
            )

        if self.candidate_top_k < self.top_k:
            raise ValueError(
                "Candidate pool must be at least top_k."
            )

        return self


class VisualChildHit(BaseModel):
    point_id: str = Field(min_length=1)

    representation: VisualRepresentation

    score: float = Field(
        allow_inf_nan=False,
    )

    rank: int = Field(ge=1)


class VisualParentHit(BaseModel):
    asset: VisualAsset

    best_child: VisualChildHit

    matched_children: list[VisualChildHit] = Field(
        min_length=1,
    )

    score: float = Field(
        allow_inf_nan=False,
    )

    rank: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_parent(
        self,
    ) -> "VisualParentHit":

        for child in self.matched_children:
            if child.representation.asset != self.asset:
                raise ValueError(
                    "Visual child parent mismatch."
                )

        if self.best_child not in self.matched_children:
            raise ValueError(
                "Best child is missing from matched children."
            )

        if self.score != self.best_child.score:
            raise ValueError(
                "Parent score mismatch."
            )

        return self


class VisualSearchResponse(BaseModel):
    query: str

    retrieval_method: str

    top_k: int = Field(ge=1)

    total_child_hits: int = Field(ge=0)

    total_parent_candidates: int = Field(ge=0)

    total_results: int = Field(ge=0)

    retrieval_time_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    results: list[VisualParentHit] = Field(
        default_factory=list,
    )

    @model_validator(mode="after")
    def validate_response(
        self,
    ) -> "VisualSearchResponse":

        if self.total_results != len(self.results):
            raise ValueError(
                "Visual result count mismatch."
            )

        if self.total_results > self.top_k:
            raise ValueError(
                "Visual result limit exceeded."
            )

        if not (
            self.total_results
            <= self.total_parent_candidates
            <= self.total_child_hits
        ):
            raise ValueError(
                "Invalid visual retrieval counts."
            )

        asset_ids = [
            item.asset.asset_id
            for item in self.results
        ]

        if len(asset_ids) != len(set(asset_ids)):
            raise ValueError(
                "Duplicate visual parents."
            )

        return self


class VisualHybridSearchRequest(VisualSearchRequest):
    parent_candidate_top_k: int = Field(
        default=20,
        ge=1,
        le=20,
    )

    rrf_k: int = Field(
        default=60,
        ge=1,
        le=1000,
    )

    @model_validator(mode="after")
    def validate_hybrid_request(
        self,
    ) -> "VisualHybridSearchRequest":

        if self.parent_candidate_top_k < self.top_k:
            raise ValueError(
                "Parent candidate pool must be at least top_k."
            )

        if (
            self.candidate_top_k
            < self.parent_candidate_top_k
        ):
            raise ValueError(
                "Child candidate pool must be at least "
                "the parent candidate pool."
            )

        return self


class VisualFusedParentHit(BaseModel):
    asset: VisualAsset

    dense_hit: VisualParentHit | None = None

    sparse_hit: VisualParentHit | None = None

    dense_contribution: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    sparse_contribution: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    rrf_score: float = Field(
        gt=0,
        allow_inf_nan=False,
    )

    fused_rank: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_fused_parent(
        self,
    ) -> "VisualFusedParentHit":

        if self.dense_hit is None and self.sparse_hit is None:
            raise ValueError(
                "At least one retrieval hit is required."
            )

        for hit, contribution in (
            (self.dense_hit, self.dense_contribution),
            (self.sparse_hit, self.sparse_contribution),
        ):
            if hit is None:
                if contribution != 0:
                    raise ValueError(
                        "Missing hit must contribute zero."
                    )
            else:
                if hit.asset != self.asset:
                    raise ValueError(
                        "Fused parent metadata mismatch."
                    )

                if contribution <= 0:
                    raise ValueError(
                        "Retrieved hit must contribute positively."
                    )

        expected = (
            self.dense_contribution
            + self.sparse_contribution
        )

        if abs(self.rrf_score - expected) > 1e-12:
            raise ValueError(
                "Invalid combined RRF score."
            )

        return self


class VisualHybridSearchResponse(BaseModel):
    query: str

    retrieval_method: str = "visual_hybrid_rrf"

    top_k: int = Field(ge=1)

    rrf_k: int = Field(ge=1)

    dense_child_hits: int = Field(ge=0)

    sparse_child_hits: int = Field(ge=0)

    dense_parent_results: int = Field(ge=0)

    sparse_parent_results: int = Field(ge=0)

    shared_parents: int = Field(ge=0)

    total_parent_candidates: int = Field(ge=0)

    total_results: int = Field(ge=0)

    dense_time_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    sparse_time_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    fusion_time_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    retrieval_time_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    results: list[VisualFusedParentHit] = Field(
        default_factory=list,
    )

    @model_validator(mode="after")
    def validate_hybrid_response(
        self,
    ) -> "VisualHybridSearchResponse":

        if self.total_results != len(self.results):
            raise ValueError(
                "Fused result count mismatch."
            )

        if self.total_results > self.top_k:
            raise ValueError(
                "Fused result limit exceeded."
            )

        if self.total_results > self.total_parent_candidates:
            raise ValueError(
                "Invalid fused candidate count."
            )

        if self.shared_parents > min(
            self.dense_parent_results,
            self.sparse_parent_results,
        ):
            raise ValueError(
                "Invalid shared parent count."
            )

        expected = (
            self.dense_parent_results
            + self.sparse_parent_results
            - self.shared_parents
        )

        if expected != self.total_parent_candidates:
            raise ValueError(
                "Invalid parent union count."
            )

        asset_ids = [
            item.asset.asset_id
            for item in self.results
        ]

        if len(asset_ids) != len(set(asset_ids)):
            raise ValueError(
                "Duplicate fused visual parents."
            )

        if [
            item.fused_rank
            for item in self.results
        ] != list(range(1, self.total_results + 1)):
            raise ValueError(
                "Invalid fused ranking sequence."
            )

        return self
