from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.models.multimodal_context import (
    MultimodalTextSource,
    MultimodalVisualSource,
)
from app.models.multimodal_rag import VisualRetrievalStrategy
from app.models.rag import RetrievalStrategy, TokenUsage


class MultimodalRAGResponse(BaseModel):
    exchange_id: str | None = None
    question: str = Field(min_length=1)

    answer: str = Field(min_length=1)

    model: str = Field(min_length=1)

    status: Literal[
        "answered",
        "insufficient_evidence",
        "invalid_citations",
    ]

    retrieval_strategy: RetrievalStrategy

    visual_strategy: VisualRetrievalStrategy

    visual_enabled: bool

    sources: list[
        MultimodalTextSource | MultimodalVisualSource
    ] = Field(default_factory=list)

    cited_source_ids: list[int] = Field(
        default_factory=list,
    )

    retrieved_text_chunks: int = Field(ge=0)

    retrieved_visual_assets: int = Field(ge=0)

    context_text_sources: int = Field(ge=0)

    context_visual_sources: int = Field(ge=0)

    used_text_sources: int = Field(ge=0)

    used_visual_sources: int = Field(ge=0)

    skipped_text_sources: int = Field(ge=0)

    skipped_visual_sources: int = Field(ge=0)

    total_image_bytes: int = Field(ge=0)

    retrieval_time_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    context_time_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    generation_time_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    total_time_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    generation_performed: bool

    usage: TokenUsage = Field(
        default_factory=TokenUsage,
    )

    @model_validator(mode="after")
    def validate_response(
        self,
    ) -> "MultimodalRAGResponse":

        source_ids = [
            source.source_id
            for source in self.sources
        ]

        if source_ids != sorted(set(source_ids)):
            raise ValueError(
                "Response source IDs must be "
                "unique and ordered."
            )

        if source_ids != self.cited_source_ids:
            raise ValueError(
                "Response citation IDs do not "
                "match returned sources."
            )

        actual_text = sum(
            source.modality == "text"
            for source in self.sources
        )

        actual_visual = sum(
            source.modality == "visual"
            for source in self.sources
        )

        if actual_text != self.used_text_sources:
            raise ValueError(
                "Used text source count mismatch."
            )

        if actual_visual != self.used_visual_sources:
            raise ValueError(
                "Used visual source count mismatch."
            )

        if not (
            self.used_text_sources
            <= self.context_text_sources
            <= self.retrieved_text_chunks
        ):
            raise ValueError(
                "Invalid text source counts."
            )

        if not (
            self.used_visual_sources
            <= self.context_visual_sources
            <= self.retrieved_visual_assets
        ):
            raise ValueError(
                "Invalid visual source counts."
            )

        if (
            self.context_text_sources
            + self.skipped_text_sources
            != self.retrieved_text_chunks
        ):
            raise ValueError(
                "Text evidence accounting mismatch."
            )

        if (
            self.context_visual_sources
            + self.skipped_visual_sources
            != self.retrieved_visual_assets
        ):
            raise ValueError(
                "Visual evidence accounting mismatch."
            )

        if not self.visual_enabled and (
            self.retrieved_visual_assets
            or self.context_visual_sources
            or self.used_visual_sources
            or self.total_image_bytes
        ):
            raise ValueError(
                "Text-only responses cannot "
                "contain visual evidence."
            )

        if self.status == "answered":
            if not self.sources:
                raise ValueError(
                    "Answered responses require citations."
                )

            if not self.generation_performed:
                raise ValueError(
                    "Answered responses require generation."
                )

        elif self.sources:
            raise ValueError(
                "Rejected answers cannot expose "
                "cited sources."
            )

        if not self.generation_performed and (
            self.generation_time_ms
            or self.usage.input_tokens
            or self.usage.output_tokens
            or self.usage.total_tokens
        ):
            raise ValueError(
                "Generation metrics require "
                "a generation request."
            )

        return self
