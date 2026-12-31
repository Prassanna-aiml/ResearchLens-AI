from threading import Lock
from time import perf_counter

from app.models.multimodal_rag import (
    MultimodalRAGRequest,
    VisualEvidenceHit,
    VisualEvidenceResponse,
)
from app.models.visual_retrieval import (
    VisualHybridSearchRequest,
    VisualSearchRequest,
)
from app.multimodal.visual_dense_search import (
    VisualDenseSearchService,
)
from app.multimodal.visual_hybrid_search import (
    VisualHybridSearchService,
)
from app.multimodal.visual_reference_lookup import (
    VisualReferenceLookup,
)
from app.multimodal.visual_reference_merger import (
    VisualReferenceMerger,
)
from app.multimodal.visual_reference_parser import (
    parse_visual_references,
)
from app.multimodal.visual_sparse_search import (
    VisualSparseSearchService,
)
from app.multimodal.visual_vector_store import (
    VisualVectorStore,
)


class VisualRetrievalRouter:
    """Normalize visual retrieval strategies."""

    def __init__(
        self,
        dense_service: VisualDenseSearchService | None = None,
        sparse_service: VisualSparseSearchService | None = None,
        hybrid_service: VisualHybridSearchService | None = None,
        vector_store: VisualVectorStore | None = None,
        reference_lookup: VisualReferenceLookup | None = None,
    ):
        self._dense_service = dense_service
        self._sparse_service = sparse_service
        self._hybrid_service = hybrid_service
        self._vector_store = vector_store
        self._reference_lookup = reference_lookup

        self._lock = Lock()

    def _get_store(self) -> VisualVectorStore:
        # Called only while holding the service lock.
        if self._vector_store is None:
            self._vector_store = VisualVectorStore()

        return self._vector_store

    def get_reference_lookup(self) -> VisualReferenceLookup:
        with self._lock:
            if self._reference_lookup is None:
                self._reference_lookup = VisualReferenceLookup(
                    self._get_store()
                )

            return self._reference_lookup

    def get_dense_service(
        self,
    ) -> VisualDenseSearchService:

        with self._lock:
            if self._dense_service is None:
                self._dense_service = (
                    VisualDenseSearchService(
                        vector_store=self._get_store(),
                    )
                )

            return self._dense_service

    def get_sparse_service(
        self,
    ) -> VisualSparseSearchService:

        with self._lock:
            if self._sparse_service is None:
                self._sparse_service = (
                    VisualSparseSearchService(
                        vector_store=self._get_store(),
                    )
                )

            return self._sparse_service

    def get_hybrid_service(
        self,
    ) -> VisualHybridSearchService:

        with self._lock:
            if self._hybrid_service is not None:
                return self._hybrid_service

        dense = self.get_dense_service()
        sparse = self.get_sparse_service()

        with self._lock:
            if self._hybrid_service is None:
                self._hybrid_service = (
                    VisualHybridSearchService(
                        dense_service=dense,
                        sparse_service=sparse,
                    )
                )

            return self._hybrid_service

    def search(
        self,
        request: MultimodalRAGRequest,
    ) -> VisualEvidenceResponse:

        started = perf_counter()

        strategy = request.visual_strategy

        base_request = VisualSearchRequest(
            query=request.query,
            document_ids=request.document_ids,
            visual_types=request.visual_types,
            top_k=request.visual_top_k,
            candidate_top_k=request.visual_candidate_top_k,
            score_threshold=request.visual_score_threshold,
        )

        results = []

        if strategy == "hybrid_rrf":
            parent_pool = min(
                20,
                request.visual_candidate_top_k,
            )

            response = self.get_hybrid_service().search(
                VisualHybridSearchRequest(
                    **base_request.model_dump(),
                    parent_candidate_top_k=parent_pool,
                )
            )

            for hit in response.results:
                results.append(
                    VisualEvidenceHit(
                        asset=hit.asset,
                        strategy=strategy,
                        rank=hit.fused_rank,
                        score=hit.rrf_score,
                        dense_hit=hit.dense_hit,
                        sparse_hit=hit.sparse_hit,
                        rrf_score=hit.rrf_score,
                    )
                )

            total_candidates = (
                response.total_parent_candidates
            )

        else:
            if strategy == "dense":
                service = self.get_dense_service()

            elif strategy == "bm25":
                service = self.get_sparse_service()

            else:
                raise ValueError(
                    f"Unsupported visual strategy: {strategy}"
                )

            response = service.search(base_request)

            for rank, hit in enumerate(
                response.results,
                start=1,
            ):
                results.append(
                    VisualEvidenceHit(
                        asset=hit.asset,
                        strategy=strategy,
                        rank=rank,
                        score=hit.score,
                        dense_hit=(
                            hit if strategy == "dense"
                            else None
                        ),
                        sparse_hit=(
                            hit if strategy == "bm25"
                            else None
                        ),
                    )
                )

            total_candidates = (
                response.total_parent_candidates
            )

        if response.query != request.query:
            raise ValueError(
                "Visual retrieval query mismatch."
            )

        references = parse_visual_references(request.query)

        if references and request.document_ids:
            exact_assets = self.get_reference_lookup().lookup(
                references=references,
                document_ids=request.document_ids,
                visual_types=request.visual_types,
            )

            if exact_assets:
                ranked_ids = {
                    hit.asset.asset_id for hit in results
                }

                exact_ids = {
                    asset.asset_id for asset in exact_assets
                }

                results = VisualReferenceMerger.merge(
                    exact_assets=exact_assets,
                    ranked_hits=results,
                    strategy=strategy,
                    top_k=request.visual_top_k,
                )

                # Count the confirmed union of returned candidates.
                # The complete ranked candidate pool is not exposed.
                total_candidates = max(
                    total_candidates,
                    len(ranked_ids | exact_ids),
                )

        allowed_ids = set(request.document_ids)
        allowed_types = set(request.visual_types)

        for hit in results:
            if (
                allowed_ids
                and hit.asset.document_id not in allowed_ids
            ):
                raise ValueError(
                    "Visual retrieval escaped document scope."
                )

            if (
                allowed_types
                and hit.asset.visual_type not in allowed_types
            ):
                raise ValueError(
                    "Visual retrieval escaped type filter."
                )

        return VisualEvidenceResponse(
            query=request.query,
            strategy=strategy,
            top_k=request.visual_top_k,
            total_candidates=total_candidates,
            total_results=len(results),
            retrieval_time_ms=round(
                (perf_counter() - started) * 1000,
                2,
            ),
            results=results,
        )
