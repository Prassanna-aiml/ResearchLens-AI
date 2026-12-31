from app.models.visual_retrieval import (
    VisualChildHit,
    VisualParentHit,
)


def aggregate_visual_parents(
    children: list[VisualChildHit],
) -> list[VisualParentHit]:

    groups: dict[str, list[VisualChildHit]] = {}

    seen_points = set()

    for child in children:
        if child.point_id in seen_points:
            raise ValueError(
                "Duplicate visual child point."
            )

        seen_points.add(child.point_id)

        asset_id = (
            child.representation.asset.asset_id
        )

        groups.setdefault(
            asset_id,
            [],
        ).append(child)

    parents = []

    for matches in groups.values():
        ordered = sorted(
            matches,
            key=lambda child: (
                -child.score,
                child.rank,
                child.point_id,
            ),
        )

        best = ordered[0]

        parents.append(
            VisualParentHit(
                asset=best.representation.asset,
                best_child=best,
                matched_children=ordered,
                score=best.score,
                rank=1,
            )
        )

    parents.sort(
        key=lambda parent: (
            -parent.score,
            parent.best_child.rank,
            parent.asset.asset_id,
        )
    )

    return [
        parent.model_copy(
            update={"rank": rank}
        )
        for rank, parent in enumerate(
            parents,
            start=1,
        )
    ]
