from time import perf_counter

from app.models.retrieval import (
    FusedSearchRequest,
    FusedSearchResponse,
    HybridSearchRequest,
)
from app.retrieval.hybrid_search import HybridSearchService
from app.retrieval.rank_fusion import ReciprocalRankFusion


class FusedSearchService:
    """Coordinate hybrid retrieval and reciprocal rank fusion."""

    def __init__(
        self,
        hybrid_service: HybridSearchService | None = None,
    ):
        self.hybrid_service = (
            hybrid_service
            if hybrid_service is not None
            else HybridSearchService()
        )

    def search(
        self,
        request: FusedSearchRequest,
    ) -> FusedSearchResponse:
        start_time = perf_counter()

        fusion = ReciprocalRankFusion(
            k=request.rrf_k,
        )

        hybrid_request = HybridSearchRequest(
            query=request.query,
            document_ids=request.document_ids,
            top_k=request.top_k,
            dense_top_k=request.dense_top_k,
            sparse_top_k=request.sparse_top_k,
            score_threshold=request.score_threshold,
        )

        hybrid_response = self.hybrid_service.search(
            hybrid_request,
        )

        fusion_start = perf_counter()

        results = fusion.fuse(
            candidates=hybrid_response.candidates,
            top_k=request.top_k,
        )

        fusion_time_ms = (
            perf_counter() - fusion_start
        ) * 1000

        retrieval_time_ms = (
            perf_counter() - start_time
        ) * 1000

        return FusedSearchResponse(
            query=request.query,
            top_k=request.top_k,
            rrf_k=request.rrf_k,
            dense_results=hybrid_response.dense_results,
            sparse_results=hybrid_response.sparse_results,
            total_candidates=hybrid_response.total_candidates,
            duplicate_candidates=hybrid_response.duplicate_candidates,
            total_results=len(results),
            dense_time_ms=hybrid_response.dense_time_ms,
            sparse_time_ms=hybrid_response.sparse_time_ms,
            hybrid_time_ms=hybrid_response.retrieval_time_ms,
            fusion_time_ms=round(fusion_time_ms, 4),
            retrieval_time_ms=round(retrieval_time_ms, 2),
            results=results,
        )
