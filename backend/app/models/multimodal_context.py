import hashlib
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.models.multimodal_rag import VisualRetrievalStrategy
from app.models.rag import RAGSource
from app.models.table import TableStructureStatus
from app.models.visual import VisualAsset


class MultimodalTextSource(RAGSource):
    modality: Literal["text"] = "text"


class MultimodalVisualSource(BaseModel):
    source_id: int = Field(ge=1)

    modality: Literal["visual"] = "visual"

    asset: VisualAsset

    retrieval_strategy: VisualRetrievalStrategy

    retrieval_rank: int = Field(ge=1)

    retrieval_score: float | None = Field(
        allow_inf_nan=False,
    )

    exact_reference: bool = False

    table_structure_status: (
        TableStructureStatus | None
    ) = None

    citation: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_retrieval_provenance(self) -> "MultimodalVisualSource":
        if self.exact_reference and self.retrieval_score is not None:
            raise ValueError(
                "Exact reference sources cannot have similarity scores."
            )

        if not self.exact_reference and self.retrieval_score is None:
            raise ValueError(
                "Ranked visual sources require retrieval scores."
            )

        return self


class MultimodalContextMetadata(BaseModel):
    text_sources: list[MultimodalTextSource] = Field(
        default_factory=list,
    )

    visual_sources: list[MultimodalVisualSource] = Field(
        default_factory=list,
    )

    text_characters: int = Field(ge=0)

    visual_metadata_characters: int = Field(ge=0)

    total_image_bytes: int = Field(ge=0)

    skipped_text_sources: int = Field(ge=0)

    skipped_visual_sources: int = Field(ge=0)

    @property
    def total_sources(self) -> int:
        return len(self.text_sources) + len(
            self.visual_sources
        )

    @property
    def source_ids(self) -> set[int]:
        return {
            source.source_id
            for source in (
                self.text_sources
                + self.visual_sources
            )
        }

    @model_validator(mode="after")
    def validate_context(
        self,
    ) -> "MultimodalContextMetadata":

        ids = [
            source.source_id
            for source in (
                self.text_sources
                + self.visual_sources
            )
        ]

        if ids != list(range(1, len(ids) + 1)):
            raise ValueError(
                "Context citation IDs must be contiguous."
            )

        asset_ids = [
            source.asset.asset_id
            for source in self.visual_sources
        ]

        if len(asset_ids) != len(set(asset_ids)):
            raise ValueError(
                "Duplicate visual context assets."
            )

        expected_bytes = sum(
            source.asset.size_bytes
            for source in self.visual_sources
        )

        if self.total_image_bytes != expected_bytes:
            raise ValueError(
                "Context image byte count mismatch."
            )

        return self


@dataclass(frozen=True)
class MultimodalImagePart:
    source_id: int

    mime_type: str

    image_bytes: bytes

    content_sha256: str

    def __post_init__(self):
        if self.source_id < 1:
            raise ValueError(
                "Invalid image source ID."
            )

        if self.mime_type != "image/png":
            raise ValueError(
                "Unsupported image MIME type."
            )

        if not isinstance(self.image_bytes, bytes):
            raise TypeError(
                "Image content must be bytes."
            )

        if not self.image_bytes.startswith(
            b"\x89PNG\r\n\x1a\n"
        ):
            raise ValueError(
                "Invalid PNG signature."
            )

        actual_hash = hashlib.sha256(
            self.image_bytes
        ).hexdigest()

        if actual_hash != self.content_sha256:
            raise ValueError(
                "Image checksum mismatch."
            )


@dataclass(frozen=True)
class MultimodalContext:
    metadata: MultimodalContextMetadata

    text_context: str

    visual_context: str

    images: tuple[MultimodalImagePart, ...]

    def __post_init__(self):
        expected_ids = [
            source.source_id
            for source in self.metadata.visual_sources
        ]

        actual_ids = [
            image.source_id
            for image in self.images
        ]

        if expected_ids != actual_ids:
            raise ValueError(
                "Image and citation IDs do not match."
            )

        for source, image in zip(
            self.metadata.visual_sources,
            self.images,
            strict=True,
        ):
            if (
                source.asset.content_sha256
                != image.content_sha256
            ):
                raise ValueError(
                    "Image and asset checksums differ."
                )

            if source.asset.size_bytes != len(
                image.image_bytes
            ):
                raise ValueError(
                    "Image and asset sizes differ."
                )

        if len(self.text_context) != (
            self.metadata.text_characters
        ):
            raise ValueError(
                "Text context length mismatch."
            )

        if len(self.visual_context) != (
            self.metadata.visual_metadata_characters
        ):
            raise ValueError(
                "Visual context length mismatch."
            )
