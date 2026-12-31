from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from typing import Protocol

from app.models.multimodal_rag import (
    MultimodalRAGRequest,
    MultimodalRetrievalResponse,
    VisualEvidenceResponse,
)
from app.models.rag import RAGRequest
from app.models.retrieval import SearchResponse
from app.multimodal.visual_retrieval_router import (
    VisualRetrievalRouter,
)
from app.retrieval.retrieval_router import RetrievalRouter


class TextRetrievalService(Protocol):
    def search(
        self,
        request: RAGRequest,
    ) -> SearchResponse:
        ...


class VisualRetrievalService(Protocol):
    def search(
        self,
        request: MultimodalRAGRequest,
    ) -> VisualEvidenceResponse:
        ...


class MultimodalRetrievalOrchestrator:
    """Retrieve independent text and visual evidence."""

    def __init__(
        self,
        text_service: TextRetrievalService | None = None,
        visual_service: VisualRetrievalService | None = None,
    ):
        self.text_service = (
            text_service
            if text_service is not None
            else RetrievalRouter()
        )

        self.visual_service = (
            visual_service
            if visual_service is not None
            else VisualRetrievalRouter()
        )

    def search(
        self,
        request: MultimodalRAGRequest,
    ) -> MultimodalRetrievalResponse:

        started = perf_counter()

        text_request = RAGRequest(
            query=request.query,
            document_ids=request.document_ids,
            top_k=request.top_k,
            score_threshold=request.score_threshold,
            retrieval_strategy=request.retrieval_strategy,
        )

        visual_response = None

        if request.include_visuals:
            with ThreadPoolExecutor(
                max_workers=2,
                thread_name_prefix="multimodal-retrieval",
            ) as executor:

                text_future = executor.submit(
                    self.text_service.search,
                    text_request,
                )

                visual_future = executor.submit(
                    self.visual_service.search,
                    request,
                )

                text_response = text_future.result()

                visual_response = visual_future.result()

        else:
            text_response = self.text_service.search(
                text_request
            )

        return MultimodalRetrievalResponse(
            query=request.query,
            document_ids=request.document_ids,
            text_strategy=request.retrieval_strategy,
            visual_strategy=request.visual_strategy,
            visual_enabled=request.include_visuals,
            text_response=text_response,
            visual_response=visual_response,
            retrieval_time_ms=round(
                (perf_counter() - started) * 1000,
                2,
            ),
        )
