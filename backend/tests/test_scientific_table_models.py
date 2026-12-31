import pytest
from pydantic import ValidationError

from app.models.table import (
    ScientificTable,
    TableDetectionStrategy,
    TableExtractionResult,
    TableStructure,
    TableStructureStatus,
)
from app.models.visual import (
    BoundingBox,
    VisualAsset,
    VisualExtractionMethod,
    VisualType,
)

DOCUMENT_ID = "a" * 64
ASSET_ID = "b" * 64
FILENAME = "research.pdf"


@pytest.fixture
def structure_data():
    return {
        "strategy": TableDetectionStrategy.LINES_STRICT,
        "row_count": 2,
        "column_count": 2,
        "headers": ["Model", "Accuracy"],
        "rows": [
            ["Model A", "90.0"],
            ["Model B", "95.0"],
        ],
        "external_header": False,
        "region_text": (
            "Model Accuracy\n"
            "Model A 90.0\n"
            "Model B 95.0"
        ),
        "populated_cell_density": 1.0,
        "multiline_cell_count": 0,
        "missing_cell_count": 0,
        "structure_status": (
            TableStructureStatus.NATIVE_UNVERIFIED
        ),
        "warnings": [],
    }


@pytest.fixture
def structure(structure_data):
    return TableStructure(**structure_data)


@pytest.fixture
def table_asset():
    return VisualAsset(
        asset_id=ASSET_ID,
        document_id=DOCUMENT_ID,
        filename=FILENAME,
        page_number=2,
        visual_type=VisualType.TABLE,
        label="Table 1",
        caption="Table 1: Experimental results.",
        bbox=BoundingBox(
            x0=10,
            y0=20,
            x1=200,
            y1=150,
        ),
        extraction_method=(
            VisualExtractionMethod.TABLE_REGION
        ),
        relative_path=(
            f"{DOCUMENT_ID}/{ASSET_ID}.png"
        ),
        mime_type="image/png",
        width_pixels=380,
        height_pixels=260,
        size_bytes=2048,
        content_sha256="c" * 64,
    )


@pytest.fixture
def scientific_table(table_asset, structure):
    return ScientificTable(
        asset=table_asset,
        structure=structure,
    )


def test_valid_table_structure(structure):
    assert structure.row_count == 2
    assert structure.column_count == 2
    assert structure.headers == ["Model", "Accuracy"]
    assert structure.rows[1] == ["Model B", "95.0"]
    assert structure.populated_cell_density == 1.0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("row_count", 0),
        ("row_count", -1),
        ("row_count", 3),
        ("column_count", 0),
        ("column_count", -1),
        ("column_count", 3),
        ("headers", ["Model"]),
        ("headers", ["A", "B", "C"]),
        ("rows", [["A", "90"]]),
        ("rows", [["A"], ["B", "95"]]),
        ("rows", [["A", "90", "extra"], ["B", "95"]]),
        ("populated_cell_density", -0.1),
        ("populated_cell_density", 1.1),
        ("multiline_cell_count", -1),
        ("missing_cell_count", -1),
        ("strategy", "invalid"),
        ("structure_status", "invalid"),
    ],
)
def test_invalid_table_structure(
    structure_data,
    field,
    value,
):
    structure_data[field] = value

    with pytest.raises(ValidationError):
        TableStructure(**structure_data)


def test_valid_scientific_table(scientific_table):
    assert scientific_table.asset.visual_type == (
        VisualType.TABLE
    )

    assert scientific_table.asset.label == "Table 1"
    assert scientific_table.structure.row_count == 2


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("visual_type", VisualType.FIGURE),
        (
            "extraction_method",
            VisualExtractionMethod.EMBEDDED_IMAGE,
        ),
        ("label", ""),
        ("caption", ""),
    ],
)
def test_invalid_scientific_table(
    table_asset,
    structure,
    field,
    value,
):
    asset = table_asset.model_copy(
        update={field: value}
    )

    with pytest.raises(ValidationError):
        ScientificTable(
            asset=asset,
            structure=structure,
        )


def test_valid_table_extraction(scientific_table):
    result = TableExtractionResult(
        document_id=DOCUMENT_ID,
        filename=FILENAME,
        total_tables=1,
        tables=[scientific_table],
        extraction_time_ms=10,
    )

    assert result.total_tables == 1
    assert result.tables == [scientific_table]


def test_empty_table_extraction():
    result = TableExtractionResult(
        document_id=DOCUMENT_ID,
        filename=FILENAME,
        total_tables=0,
        tables=[],
        extraction_time_ms=0,
    )

    assert result.total_tables == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("total_tables", 0),
        ("total_tables", 2),
        ("total_tables", -1),
        ("document_id", "d" * 64),
        ("filename", "different.pdf"),
        ("extraction_time_ms", -1),
    ],
)
def test_invalid_table_extraction(
    scientific_table,
    field,
    value,
):
    data = {
        "document_id": DOCUMENT_ID,
        "filename": FILENAME,
        "total_tables": 1,
        "tables": [scientific_table],
        "extraction_time_ms": 10,
    }

    data[field] = value

    with pytest.raises(ValidationError):
        TableExtractionResult(**data)


def test_duplicate_table_assets_rejected(scientific_table):
    with pytest.raises(ValidationError):
        TableExtractionResult(
            document_id=DOCUMENT_ID,
            filename=FILENAME,
            total_tables=2,
            tables=[
                scientific_table,
                scientific_table,
            ],
            extraction_time_ms=10,
        )


def test_scientific_table_json_round_trip(scientific_table):
    restored = ScientificTable.model_validate_json(
        scientific_table.model_dump_json()
    )

    assert restored == scientific_table
