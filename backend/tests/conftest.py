import hashlib

import pytest

from app.models.visual import (
    BoundingBox,
    VisualAsset,
    VisualExtractionMethod,
    VisualType,
)
from app.models.visual_retrieval import (
    VisualChildHit,
    VisualParentHit,
    VisualRepresentation,
    VisualRepresentationType,
)


@pytest.fixture
def visual_asset_factory():
    def create(
        number=1,
        document_id="d" * 64,
        filename="research.pdf",
        visual_type=VisualType.FIGURE,
        **overrides,
    ):
        asset_id = f"{number:064x}"

        data = {
            "asset_id": asset_id,
            "document_id": document_id,
            "filename": filename,
            "page_number": 1,
            "visual_type": visual_type,
            "label": f"Figure {number}",
            "caption": f"Scientific visual {number}",
            "bbox": BoundingBox(
                x0=10,
                y0=10,
                x1=110,
                y1=110,
            ),
            "extraction_method": (
                VisualExtractionMethod.EMBEDDED_IMAGE
            ),
            "relative_path": (
                f"{document_id}/{asset_id}.png"
            ),
            "width_pixels": 200,
            "height_pixels": 200,
            "size_bytes": 100,
            "content_sha256": "a" * 64,
        }

        data.update(overrides)

        return VisualAsset(**data)

    return create


@pytest.fixture
def visual_child_factory(visual_asset_factory):
    def create(
        asset=None,
        point_id="point-1",
        score=0.8,
        rank=1,
        segment_index=0,
        text="Transformer architecture",
    ):
        if asset is None:
            asset = visual_asset_factory()

        representation_id = hashlib.sha256(
            (
                f"{asset.asset_id}:"
                f"{segment_index}:{text}"
            ).encode()
        ).hexdigest()

        representation = VisualRepresentation(
            representation_id=representation_id,
            asset=asset,
            representation_type=(
                VisualRepresentationType.COMBINED
            ),
            segment_index=segment_index,
            text=text,
            token_count=len(text.split()),
        )

        return VisualChildHit(
            point_id=point_id,
            representation=representation,
            score=score,
            rank=rank,
        )

    return create


@pytest.fixture
def visual_parent_factory(visual_child_factory):
    def create(asset, rank=1, score=0.8):
        child = visual_child_factory(
            asset=asset,
            point_id=f"point-{asset.asset_id}",
            rank=rank,
            score=score,
        )

        return VisualParentHit(
            asset=asset,
            best_child=child,
            matched_children=[child],
            score=score,
            rank=rank,
        )

    return create
