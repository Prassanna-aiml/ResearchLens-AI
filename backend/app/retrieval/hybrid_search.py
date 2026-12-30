from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from app.models.retrieval import (
    HybridCandidate,
    HybridSearchRequest,
    HybridSearchResponse,
    RetrievedChunk,
    SearchRequest,
    SparseSearchRequest,
)
from app.retrieval.semantic_search import SemanticSearchService
from app.retrieval.sparse_search import SparseSearchService


class HybridSearchService:
    """Coordinate dense and sparse retrieval."""

    def __init__(
        self,
        dense_service: SemanticSearchService | None = None,
        sparse_service: SparseSearchService | None = None,
    ):
        self.dense_service = (
            dense_service
            if dense_service is not None
            else SemanticSearchService()
        )

        self.sparse_service = (
            sparse_service
            if sparse_service is not None
            else SparseSearchService()
        )

    @staticmethod
    def merge_candidates(
        dense_chunks: list[RetrievedChunk],
        sparse_chunks: list[RetrievedChunk],
    ) -> list[HybridCandidate]:
        """Merge retrieval results without combining scores."""

        candidates: dict[str, HybridCandidate] = {}

        for rank, chunk in enumerate(
            dense_chunks,
            start=1,
        ):
            if chunk.point_id in candidates:
                continue

            candidates[chunk.point_id] = HybridCandidate(
                chunk=chunk,
                dense_rank=rank,
                dense_score=chunk.score,
            )

        for rank, chunk in enumerate(
            sparse_chunks,
            start=1,
        ):
            existing = candidates.get(chunk.point_id)

            if existing is None:
                candidates[chunk.point_id] = HybridCandidate(
                    chunk=chunk,
                    sparse_rank=rank,
                    sparse_score=chunk.score,
                )

            elif existing.sparse_rank is None:
                candidates[chunk.point_id] = existing.model_copy(
                    update={
                        "sparse_rank": rank,
                        "sparse_score": chunk.score,
                    }
                )

        return list(candidates.values())

    def search(
        self,
        request: HybridSearchRequest,
    ) -> HybridSearchResponse:

        start_time = perf_counter()

        dense_request = SearchRequest(
            query=request.query,
            document_ids=request.document_ids,
            top_k=request.dense_top_k,
            score_threshold=request.score_threshold,
        )

        sparse_request = SparseSearchRequest(
            query=request.query,
            document_ids=request.document_ids,
            top_k=request.sparse_top_k,
        )

        with ThreadPoolExecutor(max_workers=2) as executor:
            dense_future = executor.submit(
                self.dense_service.search,
                dense_request,
            )

            sparse_future = executor.submit(
                self.sparse_service.search,
                sparse_request,
            )

            dense_response = dense_future.result()
            sparse_response = sparse_future.result()

        candidates = self.merge_candidates(
            dense_response.results,
            sparse_response.results,
        )

        dense_count = len(dense_response.results)
        sparse_count = len(sparse_response.results)

        duplicate_count = (
            dense_count
            + sparse_count
            - len(candidates)
        )

        elapsed_ms = (
            perf_counter() - start_time
        ) * 1000

        return HybridSearchResponse(
            query=request.query,
            top_k=request.top_k,
            dense_top_k=request.dense_top_k,
            sparse_top_k=request.sparse_top_k,
            dense_results=dense_count,
            sparse_results=sparse_count,
            total_candidates=len(candidates),
            duplicate_candidates=duplicate_count,
            dense_time_ms=dense_response.retrieval_time_ms,
            sparse_time_ms=sparse_response.retrieval_time_ms,
            retrieval_time_ms=round(elapsed_ms, 2),
            candidates=candidates,
        )
