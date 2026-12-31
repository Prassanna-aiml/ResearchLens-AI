from app.models.multimodal_rag import VisualRetrievalStrategy


class VisualRetrySchedule:
    """Bounded alternative visual retrieval strategies."""

    STRATEGIES: tuple[VisualRetrievalStrategy, ...] = (
        "dense",
        "hybrid_rrf",
        "bm25",
    )

    @classmethod
    def strategy_for_attempt(
        cls,
        completed_attempts: int,
    ) -> VisualRetrievalStrategy:

        if (
            isinstance(completed_attempts, bool)
            or not isinstance(completed_attempts, int)
            or completed_attempts < 0
            or completed_attempts >= len(cls.STRATEGIES)
        ):
            raise ValueError(
                "Invalid visual retrieval attempt."
            )

        return cls.STRATEGIES[completed_attempts]
