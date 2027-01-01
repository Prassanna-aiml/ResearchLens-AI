from pydantic import BaseModel, Field, field_validator

from app.discovery.identifiers import ArxivIdentifier
from app.models.document import DocumentUploadResponse


class ArxivImportRequest(BaseModel):
    """Request to import an arXiv research paper."""

    identifier: str = Field(
        min_length=1,
        max_length=256,
        description=("arXiv identifier, abstract URL, or PDF URL."),
        examples=[
            "1706.03762v7",
            "https://arxiv.org/abs/1706.03762v7",
        ],
    )

    include_visuals: bool = Field(
        default=True,
        description=("Extract and index scientific figures and tables."),
    )

    @field_validator("identifier")
    @classmethod
    def normalize_identifier(cls, value: str) -> str:
        return ArxivIdentifier.normalize(value)


class ArxivImportResponse(BaseModel):
    """Result of downloading and importing an arXiv paper."""

    arxiv_id: str
    source_url: str
    content_sha256: str
    size_bytes: int = Field(gt=0)

    download_time_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    ingestion_time_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    total_time_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    document: DocumentUploadResponse
