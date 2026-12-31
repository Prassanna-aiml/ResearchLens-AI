from app.models.multimodal_rag import (
    VisualEvidenceHit,
    VisualRetrievalStrategy,
)
from app.models.visual import VisualAsset
from app.multimodal.visual_metadata import visual_metadata_matches


class VisualReferenceMerger:
    """Prioritize explicitly requested scientific visual assets."""

    @staticmethod
    def merge(
        exact_assets: list[VisualAsset],
        ranked_hits: list[VisualEvidenceHit],
        strategy: VisualRetrievalStrategy,
        top_k: int,
    ) -> list[VisualEvidenceHit]:

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        merged: list[VisualEvidenceHit] = []
        seen: dict[str, VisualAsset] = {}

        def register(asset: VisualAsset) -> bool:
            existing = seen.get(asset.asset_id)

            if existing is not None:
                if not visual_metadata_matches(asset, existing):
                    raise ValueError(
                        "Conflicting visual asset metadata."
                    )

                return False

            seen[asset.asset_id] = asset
            return True

        # Exact references receive priority in query order.
        for asset in exact_assets:
            if not register(asset):
                continue

            merged.append(
                VisualEvidenceHit(
                    asset=asset,
                    strategy=strategy,
                    rank=len(merged) + 1,
                    score=None,
                    exact_reference=True,
                )
            )

        # Fill remaining positions with ranked evidence.
        for hit in ranked_hits:
            if hit.strategy != strategy:
                raise ValueError(
                    "Visual retrieval strategy mismatch."
                )

            if not register(hit.asset):
                continue

            merged.append(
                VisualEvidenceHit.model_validate(
                    {
                        **hit.model_dump(),
                        "rank": len(merged) + 1,
                    }
                )
            )

        return merged[:top_k]
