from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.models.table import TableStructure
from app.models.visual import VisualAsset, VisualType


class StoredVisual(BaseModel):
    asset: VisualAsset

    table_structure: TableStructure | None = None

    @model_validator(mode="after")
    def validate_visual(self) -> "StoredVisual":
        if (
            self.asset.visual_type == VisualType.TABLE
            and self.table_structure is None
        ):
            raise ValueError(
                "Table asset requires table structure."
            )

        if (
            self.asset.visual_type != VisualType.TABLE
            and self.table_structure is not None
        ):
            raise ValueError(
                "Non-table asset cannot contain "
                "table structure."
            )

        return self


class VisualManifest(BaseModel):
    schema_version: Literal[1] = 1

    document_id: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    filename: str = Field(min_length=1)

    total_assets: int = Field(ge=0)

    total_image_bytes: int = Field(ge=0)

    visuals: list[StoredVisual] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_manifest(self) -> "VisualManifest":
        if self.total_assets != len(self.visuals):
            raise ValueError(
                "Manifest asset count mismatch."
            )

        seen_ids = set()
        seen_paths = set()
        total_bytes = 0

        for visual in self.visuals:
            asset = visual.asset

            if asset.document_id != self.document_id:
                raise ValueError(
                    "Manifest document ID mismatch."
                )

            if asset.filename != self.filename:
                raise ValueError(
                    "Manifest filename mismatch."
                )

            if asset.asset_id in seen_ids:
                raise ValueError(
                    "Duplicate manifest asset ID."
                )

            expected_path = (
                f"{self.document_id}/"
                f"{asset.asset_id}.png"
            )

            if asset.relative_path != expected_path:
                raise ValueError(
                    "Invalid deterministic asset path."
                )

            if asset.relative_path in seen_paths:
                raise ValueError(
                    "Duplicate manifest asset path."
                )

            seen_ids.add(asset.asset_id)
            seen_paths.add(asset.relative_path)

            total_bytes += asset.size_bytes

        if total_bytes != self.total_image_bytes:
            raise ValueError(
                "Manifest image byte count mismatch."
            )

        return self
