from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from app.models.visual_retrieval import (
    VisualHybridSearchRequest,
    VisualHybridSearchResponse,
    VisualSearchRequest,
)
from app.multimodal.visual_dense_search import (
    VisualDenseSearchService,
)
from app.multimodal.visual_rank_fusion import (
    VisualRankFusion,
)
from app.multimodal.visual_sparse_search import (
    VisualSparseSearchService,
)
from app.multimodal.visual_vector_store import (
    VisualVectorStore,
)


class VisualHybridSearchService:
    def __init__(
        self,
        dense_service: VisualDenseSearchService | None = None,
        sparse_service: VisualSparseSearchService | None = None,
        vector_store: VisualVectorStore | None = None,
    ):
        if (
            (dense_service is None or sparse_service is None)
            and vector_store is None
        ):
            vector_store = VisualVectorStore()

        self.dense_service = (
            dense_service
            if dense_service is not None
            else VisualDenseSearchService(
                vector_store=vector_store
            )
        )

        self.sparse_service = (
            sparse_service
            if sparse_service is not None
            else VisualSparseSearchService(
                vector_store=vector_store
            )
        )

    def search(
        self,
        request: VisualHybridSearchRequest,
    ) -> VisualHybridSearchResponse:

        started = perf_counter()

        child_request = VisualSearchRequest(
            query=request.query,
            document_ids=request.document_ids,
            visual_types=request.visual_types,
            top_k=request.parent_candidate_top_k,
            candidate_top_k=request.candidate_top_k,
            score_threshold=request.score_threshold,
        )

        with ThreadPoolExecutor(
            max_workers=2
        ) as executor:

            dense_future = executor.submit(
                self.dense_service.search,
                child_request,
            )

            sparse_future = executor.submit(
                self.sparse_service.search,
                child_request,
            )

            dense = dense_future.result()

            sparse = sparse_future.result()

        dense_ids = {
            item.asset.asset_id
            for item in dense.results
        }

        sparse_ids = {
            item.asset.asset_id
            for item in sparse.results
        }

        fusion_started = perf_counter()

        results = VisualRankFusion(
            k=request.rrf_k
        ).fuse(
            dense_hits=dense.results,
            sparse_hits=sparse.results,
            top_k=request.top_k,
        )

        fusion_time = round(
            (perf_counter() - fusion_started) * 1000,
            4,
        )

        return VisualHybridSearchResponse(
            query=request.query,
            top_k=request.top_k,
            rrf_k=request.rrf_k,
            dense_child_hits=dense.total_child_hits,
            sparse_child_hits=sparse.total_child_hits,
            dense_parent_results=len(dense.results),
            sparse_parent_results=len(sparse.results),
            shared_parents=len(dense_ids & sparse_ids),
            total_parent_candidates=len(
                dense_ids | sparse_ids
            ),
            total_results=len(results),
            dense_time_ms=dense.retrieval_time_ms,
            sparse_time_ms=sparse.retrieval_time_ms,
            fusion_time_ms=fusion_time,
            retrieval_time_ms=round(
                (perf_counter() - started) * 1000,
                2,
            ),
            results=results,
        )
