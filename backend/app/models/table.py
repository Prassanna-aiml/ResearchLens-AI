from enum import Enum

from pydantic import BaseModel, Field, model_validator

from app.models.visual import (
    VisualAsset,
    VisualExtractionMethod,
    VisualType,
)


class TableDetectionStrategy(str, Enum):
    LINES_STRICT = "lines_strict"
    TEXT = "text"


class TableStructureStatus(str, Enum):
    NATIVE_UNVERIFIED = "native_unverified"
    REQUIRES_VISUAL_VERIFICATION = (
        "requires_visual_verification"
    )


class TableStructure(BaseModel):
    strategy: TableDetectionStrategy

    row_count: int = Field(ge=2)
    column_count: int = Field(ge=2)

    headers: list[str | None]

    rows: list[list[str | None]]

    external_header: bool = False

    region_text: str = ""

    populated_cell_density: float = Field(
        ge=0,
        le=1,
        allow_inf_nan=False,
    )

    multiline_cell_count: int = Field(ge=0)

    missing_cell_count: int = Field(ge=0)

    structure_status: TableStructureStatus = (
        TableStructureStatus.NATIVE_UNVERIFIED
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_structure(self) -> "TableStructure":
        if len(self.headers) != self.column_count:
            raise ValueError(
                "Header count does not match columns."
            )

        if len(self.rows) != self.row_count:
            raise ValueError(
                "Row count does not match table rows."
            )

        if any(
            len(row) != self.column_count
            for row in self.rows
        ):
            raise ValueError(
                "Table rows must have consistent width."
            )

        cells = [
            cell
            for row in self.rows
            for cell in row
        ]

        populated = sum(
            cell is not None and bool(cell.strip())
            for cell in cells
        )

        missing = len(cells) - populated

        multiline = sum(
            cell is not None and "\n" in cell
            for cell in cells
        )

        density = populated / len(cells)

        if abs(
            density - self.populated_cell_density
        ) > 1e-6:
            raise ValueError(
                "Incorrect populated cell density."
            )

        if missing != self.missing_cell_count:
            raise ValueError(
                "Incorrect missing cell count."
            )

        if multiline != self.multiline_cell_count:
            raise ValueError(
                "Incorrect multiline cell count."
            )

        if (
            multiline > 0 or missing > 0
        ) and (
            self.structure_status
            != TableStructureStatus
            .REQUIRES_VISUAL_VERIFICATION
        ):
            raise ValueError(
                "Ambiguous table structure requires "
                "visual verification."
            )

        return self


class ScientificTable(BaseModel):
    asset: VisualAsset
    structure: TableStructure

    @model_validator(mode="after")
    def validate_table(self) -> "ScientificTable":
        if self.asset.visual_type != VisualType.TABLE:
            raise ValueError(
                "Scientific table requires a table asset."
            )

        if (
            self.asset.extraction_method
            != VisualExtractionMethod.TABLE_REGION
        ):
            raise ValueError(
                "Invalid table extraction method."
            )

        if not self.asset.label.strip():
            raise ValueError(
                "Scientific table requires a label."
            )

        if not self.asset.caption.strip():
            raise ValueError(
                "Scientific table requires a caption."
            )

        return self


class TableExtractionResult(BaseModel):
    document_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)

    total_tables: int = Field(ge=0)

    tables: list[ScientificTable] = Field(
        default_factory=list
    )

    extraction_time_ms: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def validate_result(
        self,
    ) -> "TableExtractionResult":
        if self.total_tables != len(self.tables):
            raise ValueError(
                "Table count does not match results."
            )

        seen_ids = set()

        for table in self.tables:
            asset = table.asset

            if asset.document_id != self.document_id:
                raise ValueError(
                    "Table document ID mismatch."
                )

            if asset.filename != self.filename:
                raise ValueError(
                    "Table filename mismatch."
                )

            if asset.asset_id in seen_ids:
                raise ValueError(
                    "Duplicate table asset ID."
                )

            seen_ids.add(asset.asset_id)

        return self
