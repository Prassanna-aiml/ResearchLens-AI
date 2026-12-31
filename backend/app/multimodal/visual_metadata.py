from math import isclose

from app.models.visual import VisualAsset

BBOX_ABSOLUTE_TOLERANCE = 1e-6


def visual_metadata_matches(
    retrieved: VisualAsset,
    stored: VisualAsset,
) -> bool:
    """Compare visual metadata across serialization boundaries.

    Bounding box coordinates permit negligible floating-point
    differences. All other metadata must match exactly.
    """
    if retrieved.model_dump(
        exclude={"bbox"}
    ) != stored.model_dump(
        exclude={"bbox"}
    ):
        return False

    return all(
        isclose(
            getattr(retrieved.bbox, coordinate),
            getattr(stored.bbox, coordinate),
            rel_tol=0.0,
            abs_tol=BBOX_ABSOLUTE_TOLERANCE,
        )
        for coordinate in ("x0", "y0", "x1", "y1")
    )
