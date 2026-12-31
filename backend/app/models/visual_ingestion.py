from typing import Literal

from pydantic import BaseModel, Field, model_validator

VisualIngestionStatus = Literal[
    "not_requested",
    "indexed",
    "no_visuals",
    "failed",
]

VisualIngestionStage = Literal[
    "extraction",
    "representation",
    "embedding",
    "indexing",
]


class VisualIngestionResult(BaseModel):
    status: VisualIngestionStatus = "not_requested"

    total_assets: int = Field(default=0, ge=0)
    total_figures: int = Field(default=0, ge=0)
    total_tables: int = Field(default=0, ge=0)
    total_other_visuals: int = Field(default=0, ge=0)

    total_image_bytes: int = Field(default=0, ge=0)

    total_representations: int = Field(default=0, ge=0)
    total_embeddings: int = Field(default=0, ge=0)

    total_indexed: int = Field(default=0, ge=0)
    stale_points_removed: int = Field(default=0, ge=0)

    collection_name: str = ""
    embedding_dimension: int = Field(default=0, ge=0)

    extraction_time_ms: float = Field(
        default=0,
        ge=0,
        allow_inf_nan=False,
    )

    representation_time_ms: float = Field(
        default=0,
        ge=0,
        allow_inf_nan=False,
    )

    embedding_time_ms: float = Field(
        default=0,
        ge=0,
        allow_inf_nan=False,
    )

    indexing_time_ms: float = Field(
        default=0,
        ge=0,
        allow_inf_nan=False,
    )

    total_time_ms: float = Field(
        default=0,
        ge=0,
        allow_inf_nan=False,
    )

    failed_stage: VisualIngestionStage | None = None
    error_message: str | None = None

    @model_validator(mode="after")
    def validate_result(self) -> "VisualIngestionResult":
        classified_assets = (
            self.total_figures
            + self.total_tables
            + self.total_other_visuals
        )

        if classified_assets != self.total_assets:
            raise ValueError(
                "Visual asset classification count mismatch."
            )

        if not (
            self.total_indexed
            <= self.total_embeddings
            <= self.total_representations
        ):
            raise ValueError(
                "Invalid visual processing counts."
            )

        if self.status == "failed":
            if not self.failed_stage or not self.error_message:
                raise ValueError(
                    "Failed ingestion requires stage and error."
                )

        elif self.failed_stage or self.error_message:
            raise ValueError(
                "Only failed ingestion may contain errors."
            )

        if self.status in {"indexed", "no_visuals"}:
            if not self.collection_name.strip():
                raise ValueError(
                    "Successful indexing requires a collection."
                )

            if self.embedding_dimension <= 0:
                raise ValueError(
                    "Successful indexing requires a dimension."
                )

            if not (
                self.total_indexed
                == self.total_embeddings
                == self.total_representations
            ):
                raise ValueError(
                    "Successful indexing requires equal counts."
                )

        if self.status == "indexed":
            if self.total_assets == 0:
                raise ValueError(
                    "Indexed status requires visual assets."
                )

            if self.total_representations < self.total_assets:
                raise ValueError(
                    "Every asset requires a representation."
                )

        if self.status in {"no_visuals", "not_requested"} and any((
            self.total_assets,
            self.total_image_bytes,
            self.total_representations,
            self.total_embeddings,
            self.total_indexed,
        )):
            raise ValueError(
                "Empty ingestion cannot contain visual data."
            )

        return self
