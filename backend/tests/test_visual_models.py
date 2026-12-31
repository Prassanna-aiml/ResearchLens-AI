import pytest
from pydantic import ValidationError

from app.models.visual import (
    BoundingBox,
    VisualAsset,
    VisualExtractionMethod,
    VisualExtractionResult,
    VisualType,
)

DOCUMENT_ID = "a" * 64
ASSET_ID = "b" * 64
CHECKSUM = "c" * 64
FILENAME = "research.pdf"


@pytest.fixture
def asset_data():
    return {
        "asset_id": ASSET_ID,
        "document_id": DOCUMENT_ID,
        "filename": FILENAME,
        "page_number": 1,
        "visual_type": VisualType.FIGURE,
        "label": "Figure 1",
        "caption": "Figure 1: Model architecture.",
        "bbox": {
            "x0": 10,
            "y0": 20,
            "x1": 110,
            "y1": 220,
        },
        "extraction_method": (
            VisualExtractionMethod.EMBEDDED_IMAGE
        ),
        "relative_path": (
            f"{DOCUMENT_ID}/{ASSET_ID}.png"
        ),
        "mime_type": "image/png",
        "width_pixels": 200,
        "height_pixels": 400,
        "size_bytes": 1024,
        "content_sha256": CHECKSUM,
    }


@pytest.fixture
def asset(asset_data):
    return VisualAsset(**asset_data)


def test_bounding_box_dimensions():
    bbox = BoundingBox(
        x0=10,
        y0=20,
        x1=110,
        y1=220,
    )

    assert bbox.width == 100
    assert bbox.height == 200
    assert bbox.area == 20000


@pytest.mark.parametrize(
    "coordinates",
    [
        (10, 20, 10, 220),
        (10, 20, 5, 220),
        (10, 20, 110, 20),
        (10, 20, 110, 5),
        (float("nan"), 20, 110, 220),
        (10, float("inf"), 110, 220),
        (10, 20, float("inf"), 220),
        (10, 20, 110, float("-inf")),
    ],
)
def test_invalid_bounding_box(coordinates):
    with pytest.raises(ValidationError):
        BoundingBox(
            x0=coordinates[0],
            y0=coordinates[1],
            x1=coordinates[2],
            y1=coordinates[3],
        )


def test_valid_visual_asset(asset):
    assert asset.asset_id == ASSET_ID
    assert asset.document_id == DOCUMENT_ID
    assert asset.filename == FILENAME
    assert asset.visual_type == VisualType.FIGURE
    assert asset.page_number == 1
    assert asset.bbox.area == 20000
    assert asset.mime_type == "image/png"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("asset_id", ""),
        ("asset_id", "invalid"),
        ("asset_id", "g" * 64),
        ("document_id", ""),
        ("filename", ""),
        ("page_number", 0),
        ("page_number", -1),
        ("visual_type", "unsupported"),
        ("extraction_method", "unsupported"),
        ("relative_path", ""),
        ("relative_path", "/tmp/image.png"),
        ("relative_path", "../image.png"),
        ("relative_path", "folder/../../image.png"),
        ("relative_path", "image.jpg"),
        ("mime_type", "image/jpeg"),
        ("width_pixels", 0),
        ("height_pixels", 0),
        ("size_bytes", 0),
        ("size_bytes", -1),
        ("content_sha256", "invalid"),
        ("content_sha256", "g" * 64),
    ],
)
def test_invalid_visual_asset(asset_data, field, value):
    asset_data[field] = value

    with pytest.raises(ValidationError):
        VisualAsset(**asset_data)


@pytest.mark.parametrize("visual_type", list(VisualType))
def test_supported_visual_types(asset_data, visual_type):
    asset_data["visual_type"] = visual_type

    result = VisualAsset(**asset_data)

    assert result.visual_type == visual_type


def test_visual_asset_json_round_trip(asset):
    restored = VisualAsset.model_validate_json(
        asset.model_dump_json()
    )

    assert restored == asset


def test_valid_extraction_result(asset):
    result = VisualExtractionResult(
        document_id=DOCUMENT_ID,
        filename=FILENAME,
        total_assets=1,
        assets=[asset],
        extraction_time_ms=12.5,
    )

    assert result.total_assets == 1
    assert result.assets == [asset]
    assert result.extraction_time_ms == 12.5


def test_empty_extraction_result():
    result = VisualExtractionResult(
        document_id=DOCUMENT_ID,
        filename=FILENAME,
        total_assets=0,
        assets=[],
        extraction_time_ms=0,
    )

    assert result.total_assets == 0
    assert result.assets == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("total_assets", 0),
        ("total_assets", 2),
        ("total_assets", -1),
        ("document_id", "d" * 64),
        ("filename", "different.pdf"),
        ("extraction_time_ms", -1),
    ],
)
def test_invalid_extraction_result(asset, field, value):
    data = {
        "document_id": DOCUMENT_ID,
        "filename": FILENAME,
        "total_assets": 1,
        "assets": [asset],
        "extraction_time_ms": 10,
    }

    data[field] = value

    with pytest.raises(ValidationError):
        VisualExtractionResult(**data)


def test_duplicate_asset_identifiers_rejected(asset):
    with pytest.raises(ValidationError):
        VisualExtractionResult(
            document_id=DOCUMENT_ID,
            filename=FILENAME,
            total_assets=2,
            assets=[asset, asset],
            extraction_time_ms=10,
        )
