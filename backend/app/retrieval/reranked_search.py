from math import isfinite
from time import perf_counter

from app.models.retrieval import (
    FusedSearchRequest,
    RerankedCandidate,
    RerankedSearchRequest,
    RerankedSearchResponse,
)
from app.retrieval.cross_encoder import CrossEncoderService
from app.retrieval.fused_search import FusedSearchService


class RerankedSearchService:
    """Combine hybrid retrieval, RRF and neural reranking."""

    def __init__(
        self,
        fused_service: FusedSearchService | None = None,
        cross_encoder: CrossEncoderService | None = None,
    ):
        self.fused_service = (
            fused_service
            if fused_service is not None
            else FusedSearchService()
        )

        self.cross_encoder = (
            cross_encoder
            if cross_encoder is not None
            else CrossEncoderService()
        )

    def search(
        self,
        request: RerankedSearchRequest,
    ) -> RerankedSearchResponse:

        start_time = perf_counter()

        if request.candidate_top_k < request.top_k:
            raise ValueError(
                "Candidate pool cannot be smaller than top_k."
            )

        fused_request = FusedSearchRequest(
            query=request.query,
            document_ids=request.document_ids,
            top_k=request.candidate_top_k,
            dense_top_k=request.dense_top_k,
            sparse_top_k=request.sparse_top_k,
            score_threshold=request.score_threshold,
            rrf_k=request.rrf_k,
        )

        fused_response = self.fused_service.search(
            fused_request,
        )

        candidates = fused_response.results

        reranking_start = perf_counter()

        results: list[RerankedCandidate] = []

        if candidates:
            passages = [
                candidate.chunk.text
                for candidate in candidates
            ]

            scores = self.cross_encoder.score(
                request.query,
                passages,
            )

            if len(scores) != len(candidates):
                raise ValueError(
                    "Reranker score count does not match "
                    "candidate count."
                )

            if not all(isfinite(score) for score in scores):
                raise ValueError(
                    "Reranker returned non-finite scores."
                )

            ranked = sorted(
                zip(candidates, scores, strict=True),
                key=lambda item: (
                    -item[1],
                    item[0].fused_rank,
                    item[0].chunk.point_id,
                ),
            )

            results = [
                RerankedCandidate(
                    **candidate.model_dump(),
                    reranker_score=float(score),
                    reranked_rank=rank,
                )
                for rank, (candidate, score) in enumerate(
                    ranked[:request.top_k],
                    start=1,
                )
            ]

        reranking_time_ms = (
            perf_counter() - reranking_start
        ) * 1000

        retrieval_time_ms = (
            perf_counter() - start_time
        ) * 1000

        return RerankedSearchResponse(
            query=request.query,
            top_k=request.top_k,
            candidate_top_k=request.candidate_top_k,
            rrf_k=request.rrf_k,
            dense_results=fused_response.dense_results,
            sparse_results=fused_response.sparse_results,
            total_candidates=fused_response.total_candidates,
            duplicate_candidates=(
                fused_response.duplicate_candidates
            ),
            reranked_candidates=len(candidates),
            total_results=len(results),
            dense_time_ms=fused_response.dense_time_ms,
            sparse_time_ms=fused_response.sparse_time_ms,
            hybrid_time_ms=fused_response.hybrid_time_ms,
            fusion_time_ms=fused_response.fusion_time_ms,
            fused_retrieval_time_ms=(
                fused_response.retrieval_time_ms
            ),
            reranking_time_ms=round(
                reranking_time_ms,
                4,
            ),
            retrieval_time_ms=round(
                retrieval_time_ms,
                2,
            ),
            reranker_model=self.cross_encoder.model_name,
            results=results,
        )
