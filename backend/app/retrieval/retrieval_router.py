from threading import Lock

from app.core.config import settings
from app.models.rag import RAGRequest
from app.models.retrieval import (
    FusedCandidate,
    FusedSearchRequest,
    RerankedCandidate,
    RerankedSearchRequest,
    RetrievalProvenance,
    RetrievedChunk,
    SearchRequest,
    SearchResponse,
)
from app.retrieval.fused_search import FusedSearchService
from app.retrieval.reranked_search import RerankedSearchService
from app.retrieval.semantic_search import SemanticSearchService


class RetrievalRouter:
    """Route research questions to a selected retrieval strategy."""

    def __init__(
        self,
        semantic_service: SemanticSearchService | None = None,
        fused_service: FusedSearchService | None = None,
        reranked_service: RerankedSearchService | None = None,
    ):
        self._semantic_service = semantic_service
        self._fused_service = fused_service
        self._reranked_service = reranked_service

        self._service_lock = Lock()

    def get_semantic_service(self) -> SemanticSearchService:
        with self._service_lock:
            if self._semantic_service is None:
                self._semantic_service = SemanticSearchService()

            return self._semantic_service

    def get_fused_service(self) -> FusedSearchService:
        with self._service_lock:
            if self._fused_service is None:
                self._fused_service = FusedSearchService()

            return self._fused_service

    def get_reranked_service(self) -> RerankedSearchService:
        fused_service = self.get_fused_service()

        with self._service_lock:
            if self._reranked_service is None:
                self._reranked_service = RerankedSearchService(
                    fused_service=fused_service,
                )

            return self._reranked_service

    @staticmethod
    def adapt_candidate(
        candidate: FusedCandidate | RerankedCandidate,
    ) -> RetrievedChunk:
        provenance = RetrievalProvenance(
            dense_rank=candidate.dense_rank,
            dense_score=candidate.dense_score,
            sparse_rank=candidate.sparse_rank,
            sparse_score=candidate.sparse_score,
            fused_rank=candidate.fused_rank,
            rrf_score=candidate.rrf_score,
            reranked_rank=(
                candidate.reranked_rank
                if isinstance(candidate, RerankedCandidate)
                else None
            ),
            reranker_score=(
                candidate.reranker_score
                if isinstance(candidate, RerankedCandidate)
                else None
            ),
        )

        return candidate.chunk.model_copy(
            update={"provenance": provenance},
        )

    def search(
        self,
        request: RAGRequest,
    ) -> SearchResponse:

        base_request = SearchRequest(
            query=request.query,
            document_ids=request.document_ids,
            top_k=request.top_k,
            score_threshold=request.score_threshold,
        )

        strategy = request.retrieval_strategy

        if strategy == "semantic":
            response = self.get_semantic_service().search(
                base_request,
            )

            chunks = [
                chunk.model_copy(
                    update={
                        "provenance": RetrievalProvenance(
                            dense_rank=rank,
                            dense_score=chunk.score,
                        )
                    }
                )
                for rank, chunk in enumerate(
                    response.results,
                    start=1,
                )
            ]

            return response.model_copy(
                update={"results": chunks},
            )

        candidate_pool = min(
            settings.RETRIEVAL_MAX_TOP_K,
            max(
                request.top_k,
                settings.RERANKER_CANDIDATE_TOP_K,
            ),
        )

        if strategy == "hybrid_rrf":
            advanced_response = self.get_fused_service().search(
                FusedSearchRequest(
                    **base_request.model_dump(),
                    dense_top_k=candidate_pool,
                    sparse_top_k=candidate_pool,
                )
            )

        elif strategy == "reranked":
            advanced_response = (
                self.get_reranked_service().search(
                    RerankedSearchRequest(
                        **base_request.model_dump(),
                        dense_top_k=candidate_pool,
                        sparse_top_k=candidate_pool,
                        candidate_top_k=candidate_pool,
                    )
                )
            )

        else:
            raise ValueError(
                f"Unsupported retrieval strategy: {strategy}"
            )

        chunks = [
            self.adapt_candidate(candidate)
            for candidate in advanced_response.results
        ]

        return SearchResponse(
            query=request.query,
            total_results=len(chunks),
            top_k=request.top_k,
            score_threshold=request.score_threshold,
            retrieval_time_ms=(
                advanced_response.retrieval_time_ms
            ),
            results=chunks,
        )
