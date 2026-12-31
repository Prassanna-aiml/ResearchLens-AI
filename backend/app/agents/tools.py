from time import perf_counter

from app.agents.tool_result import ResearchToolResult
from app.models.agent import AgentRequest, AgentTool
from app.models.multimodal_rag import (
    MultimodalRAGRequest,
    VisualRetrievalStrategy,
)
from app.models.rag import RAGRequest
from app.services.multimodal_rag_provider import (
    get_multimodal_rag_service,
)
from app.services.multimodal_rag_service import MultimodalRAGService
from app.services.rag_provider import get_rag_service
from app.services.rag_service import RAGService


class ResearchToolExecutor:
    """Adapt agent requests to existing research services."""

    def __init__(
        self,
        text_service: RAGService | None = None,
        multimodal_service: MultimodalRAGService | None = None,
    ):
        self._text_service = text_service
        self._multimodal_service = multimodal_service

    def get_text_service(self) -> RAGService:
        if self._text_service is not None:
            return self._text_service

        return get_rag_service()

    def get_multimodal_service(self) -> MultimodalRAGService:
        if self._multimodal_service is not None:
            return self._multimodal_service

        return get_multimodal_rag_service()

    @staticmethod
    def build_text_request(
        request: AgentRequest,
        retrieval_query: str,
        top_k: int | None = None,
    ) -> RAGRequest:
        return RAGRequest(
            query=retrieval_query,
            document_ids=list(request.document_ids),
            top_k=request.top_k if top_k is None else top_k,
            retrieval_strategy="reranked",
        )

    @staticmethod
    def build_multimodal_request(
        request: AgentRequest,
        retrieval_query: str,
        top_k: int | None = None,
        visual_strategy: VisualRetrievalStrategy = "dense",
    ) -> MultimodalRAGRequest:
        if not request.allow_visuals:
            raise ValueError(
                "Visual retrieval is disabled by the user."
            )

        return MultimodalRAGRequest(
            query=retrieval_query,
            document_ids=list(request.document_ids),
            top_k=request.top_k if top_k is None else top_k,
            retrieval_strategy="reranked",
            include_visuals=True,
            visual_strategy=visual_strategy,
            visual_top_k=request.visual_top_k,
        )

    def execute(
        self,
        tool: AgentTool,
        request: AgentRequest,
        retrieval_query: str,
        top_k: int | None = None,
        visual_strategy: VisualRetrievalStrategy = "dense",
    ) -> ResearchToolResult:
        started = perf_counter()

        if tool == AgentTool.TEXT_RAG:
            text_request = self.build_text_request(
                request,
                retrieval_query,
                top_k,
            )

            response = self.get_text_service().ask(
                text_request
            )

            return ResearchToolResult(
                tool=AgentTool.TEXT_RAG,
                text_response=response,
                execution_time_ms=(
                    perf_counter() - started
                ) * 1000,
            )

        if tool == AgentTool.MULTIMODAL_RAG:
            multimodal_request = self.build_multimodal_request(
                request,
                retrieval_query,
                top_k,
                visual_strategy=visual_strategy,
            )

            response = self.get_multimodal_service().ask(
                multimodal_request
            )

            return ResearchToolResult(
                tool=AgentTool.MULTIMODAL_RAG,
                multimodal_response=response,
                execution_time_ms=(
                    perf_counter() - started
                ) * 1000,
            )

        raise ValueError(f"Unsupported research tool: {tool}")
