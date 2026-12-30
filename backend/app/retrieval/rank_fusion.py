from app.core.config import settings
from app.models.retrieval import (
    FusedCandidate,
    HybridCandidate,
)


class ReciprocalRankFusion:
    """Combine independent retrieval rankings using RRF."""

    def __init__(
        self,
        k: int = settings.RRF_K,
    ):
        if (
            isinstance(k, bool)
            or not isinstance(k, int)
            or k < 1
        ):
            raise ValueError(
                "RRF constant must be a positive integer."
            )

        self.k = k

    def contribution(
        self,
        rank: int | None,
    ) -> float:
        """Calculate one retriever's reciprocal rank contribution."""

        if rank is None:
            return 0.0

        if (
            isinstance(rank, bool)
            or not isinstance(rank, int)
            or rank < 1
        ):
            raise ValueError(
                "Retrieval rank must be a positive integer."
            )

        return 1.0 / (self.k + rank)

    def fuse(
        self,
        candidates: list[HybridCandidate],
        top_k: int,
    ) -> list[FusedCandidate]:
        """Score, sort and select unique hybrid candidates."""

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k < 1
        ):
            raise ValueError(
                "top_k must be a positive integer."
            )

        scored_candidates = []
        seen_point_ids: set[str] = set()

        for candidate in candidates:
            point_id = candidate.chunk.point_id

            if point_id in seen_point_ids:
                raise ValueError(
                    f"Duplicate hybrid candidate: {point_id}"
                )

            seen_point_ids.add(point_id)

            if (
                candidate.dense_rank is None
                and candidate.sparse_rank is None
            ):
                raise ValueError(
                    "Candidate must have at least one retrieval rank."
                )

            dense_contribution = self.contribution(
                candidate.dense_rank,
            )

            sparse_contribution = self.contribution(
                candidate.sparse_rank,
            )

            rrf_score = (
                dense_contribution
                + sparse_contribution
            )

            scored_candidates.append(
                FusedCandidate(
                    **candidate.model_dump(),
                    dense_contribution=dense_contribution,
                    sparse_contribution=sparse_contribution,
                    rrf_score=rrf_score,
                    fused_rank=1,
                )
            )

        scored_candidates.sort(
            key=lambda candidate: (
                -candidate.rrf_score,
                candidate.chunk.point_id,
            )
        )

        return [
            candidate.model_copy(
                update={"fused_rank": rank},
            )
            for rank, candidate in enumerate(
                scored_candidates[:top_k],
                start=1,
            )
        ]
