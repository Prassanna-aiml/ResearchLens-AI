from enum import Enum
from pathlib import PurePosixPath

from pydantic import BaseModel, Field, model_validator

from app.models.section import SectionMetadata


class VisualType(str, Enum):
    FIGURE = "figure"
    TABLE = "table"
    CHART = "chart"
    DIAGRAM = "diagram"
    UNKNOWN = "unknown"


class VisualExtractionMethod(str, Enum):
    EMBEDDED_IMAGE = "embedded_image"
    VECTOR_REGION = "vector_region"
    TABLE_REGION = "table_region"
    PAGE_REGION = "page_region"


class BoundingBox(BaseModel):
    x0: float = Field(allow_inf_nan=False)
    y0: float = Field(allow_inf_nan=False)
    x1: float = Field(allow_inf_nan=False)
    y1: float = Field(allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_coordinates(self) -> "BoundingBox":
        if self.x1 <= self.x0:
            raise ValueError(
                "Bounding box width must be positive."
            )

        if self.y1 <= self.y0:
            raise ValueError(
                "Bounding box height must be positive."
            )

        return self

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return self.width * self.height


class VisualAsset(BaseModel):
    asset_id: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    document_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)

    page_number: int = Field(ge=1)

    visual_type: VisualType = VisualType.UNKNOWN

    label: str = ""
    caption: str = ""

    bbox: BoundingBox

    section: SectionMetadata | None = None

    extraction_method: VisualExtractionMethod

    relative_path: str = Field(min_length=1)

    mime_type: str = "image/png"

    width_pixels: int = Field(gt=0)
    height_pixels: int = Field(gt=0)

    size_bytes: int = Field(gt=0)

    content_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    @model_validator(mode="after")
    def validate_asset(self) -> "VisualAsset":
        path = PurePosixPath(self.relative_path)

        if (
            path.is_absolute()
            or ".." in path.parts
            or "\\" in self.relative_path
            or ":" in self.relative_path
            or not path.name
        ):
            raise ValueError(
                "Visual asset path must be a safe relative path."
            )

        if self.mime_type != "image/png":
            raise ValueError(
                "Only PNG visual assets are supported."
            )

        if path.suffix.lower() != ".png":
            raise ValueError(
                "Visual asset must have a PNG extension."
            )

        if (
            self.section is not None
            and self.section.start_page > self.page_number
        ):
            raise ValueError(
                "Section cannot start after the visual asset page."
            )

        return self


class VisualExtractionResult(BaseModel):
    document_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)

    total_assets: int = Field(ge=0)

    assets: list[VisualAsset] = Field(
        default_factory=list
    )

    extraction_time_ms: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def validate_result(self) -> "VisualExtractionResult":
        if self.total_assets != len(self.assets):
            raise ValueError(
                "Visual asset count does not match total_assets."
            )

        asset_ids = set()

        for asset in self.assets:
            if asset.document_id != self.document_id:
                raise ValueError(
                    "Visual asset document ID mismatch."
                )

            if asset.filename != self.filename:
                raise ValueError(
                    "Visual asset filename mismatch."
                )

            if asset.asset_id in asset_ids:
                raise ValueError(
                    "Duplicate visual asset ID."
                )

            asset_ids.add(asset.asset_id)

        return self
