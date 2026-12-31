from app.models.visual_retrieval import (
    VisualFusedParentHit,
    VisualParentHit,
)
from app.retrieval.rank_fusion import ReciprocalRankFusion


class VisualRankFusion:
    def __init__(self, k: int = 60):
        self.rrf = ReciprocalRankFusion(k=k)

    @staticmethod
    def build_parent_map(
        hits: list[VisualParentHit],
    ) -> dict[str, VisualParentHit]:

        parents = {}

        for expected_rank, hit in enumerate(
            hits,
            start=1,
        ):
            asset_id = hit.asset.asset_id

            if asset_id in parents:
                raise ValueError(
                    "Duplicate parent in retrieval ranking."
                )

            if hit.rank != expected_rank:
                raise ValueError(
                    "Invalid parent ranking sequence."
                )

            parents[asset_id] = hit

        return parents

    def fuse(
        self,
        dense_hits: list[VisualParentHit],
        sparse_hits: list[VisualParentHit],
        top_k: int,
    ) -> list[VisualFusedParentHit]:

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k < 1
        ):
            raise ValueError(
                "top_k must be a positive integer."
            )

        dense_map = self.build_parent_map(
            dense_hits
        )

        sparse_map = self.build_parent_map(
            sparse_hits
        )

        asset_ids = (
            dense_map.keys()
            | sparse_map.keys()
        )

        fused = []

        for asset_id in sorted(asset_ids):

            dense_hit = dense_map.get(asset_id)

            sparse_hit = sparse_map.get(asset_id)

            if dense_hit is not None:
                asset = dense_hit.asset
            elif sparse_hit is not None:
                asset = sparse_hit.asset
            else:
                raise RuntimeError(
                    "Missing visual parent."
                )

            dense_contribution = (
                self.rrf.contribution(
                    dense_hit.rank
                    if dense_hit is not None
                    else None
                )
            )

            sparse_contribution = (
                self.rrf.contribution(
                    sparse_hit.rank
                    if sparse_hit is not None
                    else None
                )
            )

            fused.append(
                VisualFusedParentHit(
                    asset=asset,
                    dense_hit=dense_hit,
                    sparse_hit=sparse_hit,
                    dense_contribution=dense_contribution,
                    sparse_contribution=sparse_contribution,
                    rrf_score=(
                        dense_contribution
                        + sparse_contribution
                    ),
                    fused_rank=1,
                )
            )

        fused.sort(
            key=lambda hit: (
                -hit.rrf_score,
                hit.asset.asset_id,
            )
        )

        return [
            hit.model_copy(
                update={"fused_rank": rank}
            )
            for rank, hit in enumerate(
                fused[:top_k],
                start=1,
            )
        ]
