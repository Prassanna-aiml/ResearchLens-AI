from time import perf_counter

from qdrant_client import models

from app.models.retrieval import (
    RetrievedChunk,
    SearchRequest,
    SearchResponse,
)
from app.retrieval.embeddings import EmbeddingService
from app.retrieval.vector_store import VectorStore


class SemanticSearchService:
    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: VectorStore | None = None,
    ):
        self.embedding_service = (
            embedding_service if embedding_service is not None else EmbeddingService()
        )

        self.vector_store = vector_store if vector_store is not None else VectorStore()

    @staticmethod
    def build_document_filter(
        document_ids: list[str],
    ) -> models.Filter | None:
        if not document_ids:
            return None

        return models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchAny(any=document_ids),
                )
            ]
        )

    def search(
        self,
        request: SearchRequest,
    ) -> SearchResponse:
        start_time = perf_counter()

        query_vector = self.embedding_service.embed_query(request.query)

        document_filter = self.build_document_filter(request.document_ids)

        self.vector_store.ensure_collection()

        response = self.vector_store.client.query_points(
            collection_name=(self.vector_store.collection_name),
            query=query_vector,
            query_filter=document_filter,
            limit=request.top_k,
            score_threshold=request.score_threshold,
            with_payload=True,
            with_vectors=False,
        )

        results = []

        for point in response.points:
            payload = point.payload or {}

            filename = payload["filename"]
            page_number = payload["page_number"]

            results.append(
                RetrievedChunk(
                    point_id=str(point.id),
                    chunk_id=payload["chunk_id"],
                    document_id=payload["document_id"],
                    filename=filename,
                    page_number=page_number,
                    chunk_index=payload["chunk_index"],
                    text=payload["text"],
                    section=payload.get("section"),
                    score=float(point.score),
                    citation=(f"{filename}, p. {page_number}"),
                )
            )

        elapsed_ms = (perf_counter() - start_time) * 1000

        return SearchResponse(
            query=request.query,
            total_results=len(results),
            top_k=request.top_k,
            score_threshold=request.score_threshold,
            retrieval_time_ms=round(elapsed_ms, 2),
            results=results,
        )
