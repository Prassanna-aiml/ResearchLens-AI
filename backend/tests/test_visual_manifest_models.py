import pytest
from pydantic import ValidationError

from app.models.visual import (
    BoundingBox,
    VisualAsset,
    VisualExtractionMethod,
    VisualType,
)
from app.models.visual_manifest import (
    StoredVisual,
    VisualManifest,
)

DOCUMENT_ID = "a" * 64
ASSET_ID = "b" * 64
FILENAME = "research.pdf"


@pytest.fixture
def asset():
    return VisualAsset(
        asset_id=ASSET_ID,
        document_id=DOCUMENT_ID,
        filename=FILENAME,
        page_number=1,
        visual_type=VisualType.FIGURE,
        label="Figure 1",
        caption="Figure 1: Architecture.",
        bbox=BoundingBox(
            x0=10,
            y0=20,
            x1=110,
            y1=220,
        ),
        extraction_method=(
            VisualExtractionMethod.EMBEDDED_IMAGE
        ),
        relative_path=(
            f"{DOCUMENT_ID}/{ASSET_ID}.png"
        ),
        mime_type="image/png",
        width_pixels=200,
        height_pixels=400,
        size_bytes=1024,
        content_sha256="c" * 64,
    )


@pytest.fixture
def stored_visual(asset):
    return StoredVisual(asset=asset)


@pytest.fixture
def manifest_data(stored_visual):
    return {
        "schema_version": 1,
        "document_id": DOCUMENT_ID,
        "filename": FILENAME,
        "total_assets": 1,
        "total_image_bytes": 1024,
        "visuals": [stored_visual],
    }


def test_valid_stored_visual(stored_visual):
    assert stored_visual.asset.asset_id == ASSET_ID
    assert stored_visual.table_structure is None


def test_table_requires_structure(asset):
    table_asset = asset.model_copy(
        update={
            "visual_type": VisualType.TABLE,
            "extraction_method": (
                VisualExtractionMethod.TABLE_REGION
            ),
            "label": "Table 1",
            "caption": "Table 1: Results.",
        }
    )

    with pytest.raises(ValidationError):
        StoredVisual(asset=table_asset)


def test_valid_manifest(manifest_data):
    manifest = VisualManifest(**manifest_data)

    assert manifest.schema_version == 1
    assert manifest.total_assets == 1
    assert manifest.total_image_bytes == 1024
    assert manifest.visuals[0].asset.asset_id == ASSET_ID


def test_empty_manifest():
    manifest = VisualManifest(
        schema_version=1,
        document_id=DOCUMENT_ID,
        filename=FILENAME,
        total_assets=0,
        total_image_bytes=0,
        visuals=[],
    )

    assert manifest.total_assets == 0
    assert manifest.visuals == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", 2),
        ("document_id", "invalid"),
        ("document_id", "d" * 64),
        ("filename", ""),
        ("filename", "different.pdf"),
        ("total_assets", 0),
        ("total_assets", 2),
        ("total_assets", -1),
        ("total_image_bytes", 0),
        ("total_image_bytes", 2048),
        ("total_image_bytes", -1),
    ],
)
def test_invalid_manifest(
    manifest_data,
    field,
    value,
):
    manifest_data[field] = value

    with pytest.raises(ValidationError):
        VisualManifest(**manifest_data)


def test_duplicate_assets_rejected(
    manifest_data,
    stored_visual,
):
    manifest_data["total_assets"] = 2
    manifest_data["total_image_bytes"] = 2048
    manifest_data["visuals"] = [
        stored_visual,
        stored_visual,
    ]

    with pytest.raises(ValidationError):
        VisualManifest(**manifest_data)


def test_noncanonical_asset_path_rejected(
    manifest_data,
    asset,
):
    altered_asset = asset.model_copy(
        update={
            "relative_path": "different/image.png"
        }
    )

    manifest_data["visuals"] = [
        StoredVisual(asset=altered_asset)
    ]

    with pytest.raises(ValidationError):
        VisualManifest(**manifest_data)


def test_manifest_json_round_trip(manifest_data):
    manifest = VisualManifest(**manifest_data)

    restored = VisualManifest.model_validate_json(
        manifest.model_dump_json()
    )

    assert restored == manifest
