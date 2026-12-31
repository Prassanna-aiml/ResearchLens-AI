import pytest

from app.models.visual import BoundingBox
from app.multimodal.visual_metadata import (
    visual_metadata_matches,
)


def test_identical_metadata(visual_asset_factory):
    asset = visual_asset_factory()

    assert visual_metadata_matches(asset, asset)


def test_actual_cloud_precision_regression(
    visual_asset_factory,
):
    local = visual_asset_factory(
        bbox=BoundingBox(
            x0=119.66806030273438,
            y0=84.25202941894531,
            x1=504.72137451171875,
            y1=302.05999755859375,
        )
    )

    cloud = local.model_copy(
        update={
            "bbox": local.bbox.model_copy(
                update={"x1": 504.7213745117187}
            )
        }
    )

    assert cloud != local
    assert visual_metadata_matches(cloud, local)


@pytest.mark.parametrize(
    "coordinate",
    ["x0", "y0", "x1", "y1"],
)
def test_negligible_coordinate_difference(
    visual_asset_factory,
    coordinate,
):
    asset = visual_asset_factory()

    bbox = asset.bbox.model_copy(
        update={
            coordinate: (
                getattr(asset.bbox, coordinate)
                + 1e-8
            )
        }
    )

    changed = asset.model_copy(
        update={"bbox": bbox}
    )

    assert visual_metadata_matches(changed, asset)


@pytest.mark.parametrize(
    "coordinate",
    ["x0", "y0", "x1", "y1"],
)
def test_significant_coordinate_difference(
    visual_asset_factory,
    coordinate,
):
    asset = visual_asset_factory()

    bbox = asset.bbox.model_copy(
        update={
            coordinate: (
                getattr(asset.bbox, coordinate)
                + 0.001
            )
        }
    )

    changed = asset.model_copy(
        update={"bbox": bbox}
    )

    assert not visual_metadata_matches(changed, asset)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("asset_id", "b" * 64),
        ("document_id", "e" * 64),
        ("filename", "different.pdf"),
        ("page_number", 2),
        ("caption", "Incorrect caption"),
        ("label", "Figure 99"),
        ("content_sha256", "c" * 64),
        ("width_pixels", 999),
        ("height_pixels", 999),
        ("size_bytes", 999),
        ("relative_path", "different.png"),
    ],
)
def test_non_geometric_metadata_remains_strict(
    visual_asset_factory,
    field,
    value,
):
    asset = visual_asset_factory()

    changed = asset.model_copy(
        update={field: value}
    )

    assert not visual_metadata_matches(changed, asset)


def test_comparison_is_symmetric(
    visual_asset_factory,
):
    asset = visual_asset_factory()

    changed = asset.model_copy(
        update={
            "bbox": asset.bbox.model_copy(
                update={
                    "x1": asset.bbox.x1 + 1e-8
                }
            )
        }
    )

    assert visual_metadata_matches(asset, changed)
    assert visual_metadata_matches(changed, asset)


def test_comparison_does_not_modify_metadata(
    visual_asset_factory,
):
    asset = visual_asset_factory()

    before = asset.model_dump()

    visual_metadata_matches(asset, asset)

    assert asset.model_dump() == before
