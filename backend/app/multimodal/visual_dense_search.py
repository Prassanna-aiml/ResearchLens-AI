from time import perf_counter

from app.models.visual_retrieval import (
    VisualChildHit,
    VisualRepresentation,
    VisualSearchRequest,
    VisualSearchResponse,
)
from app.multimodal.parent_aggregation import (
    aggregate_visual_parents,
)
from app.multimodal.search_filters import (
    build_visual_filter,
)
from app.multimodal.visual_vector_store import (
    VisualVectorStore,
)
from app.retrieval.embeddings import EmbeddingService


class VisualDenseSearchService:
    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: VisualVectorStore | None = None,
    ):
        self.embedding_service = (
            embedding_service
            if embedding_service is not None
            else EmbeddingService()
        )

        self.vector_store = (
            vector_store
            if vector_store is not None
            else VisualVectorStore()
        )

    def search(
        self,
        request: VisualSearchRequest,
    ) -> VisualSearchResponse:

        started = perf_counter()

        store = self.vector_store

        store.ensure_collection()

        query_vector = (
            self.embedding_service.embed_query(
                request.query
            )
        )

        response = store.client.query_points(
            collection_name=store.collection_name,
            query=query_vector,
            query_filter=build_visual_filter(
                request
            ),
            limit=request.candidate_top_k,
            score_threshold=request.score_threshold,
            with_payload=True,
            with_vectors=False,
        )

        children = []

        for rank, point in enumerate(
            response.points,
            start=1,
        ):
            representation = (
                VisualRepresentation.model_validate(
                    point.payload
                )
            )

            children.append(
                VisualChildHit(
                    point_id=str(point.id),
                    representation=representation,
                    score=float(point.score),
                    rank=rank,
                )
            )

        parents = aggregate_visual_parents(
            children
        )

        results = parents[:request.top_k]

        return VisualSearchResponse(
            query=request.query,
            retrieval_method="visual_dense",
            top_k=request.top_k,
            total_child_hits=len(children),
            total_parent_candidates=len(parents),
            total_results=len(results),
            retrieval_time_ms=round(
                (perf_counter() - started) * 1000,
                2,
            ),
            results=results,
        )
