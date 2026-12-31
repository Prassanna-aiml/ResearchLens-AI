from time import perf_counter

from app.agents.graph import build_research_graph
from app.agents.state import AgentState, create_initial_state
from app.models.agent import (
    AgentExecutionStatus,
    AgentRequest,
    AgentTool,
)
from app.models.agent_response import AgentResponse, AgentSource
from app.models.multimodal_context import MultimodalTextSource


class AgentExecutionError(RuntimeError):
    """Invalid internal research agent execution."""


class ResearchAgentService:
    """Application service for adaptive research execution."""

    INSUFFICIENT_ANSWER = (
        "The available research evidence is insufficient "
        "to answer this question reliably."
    )

    FAILED_ANSWER = (
        "The research answer could not be validated "
        "against the available evidence."
    )

    def __init__(self, graph=None):
        self.graph = (
            graph
            if graph is not None
            else build_research_graph()
        )

    def ask(
        self,
        request: AgentRequest,
    ) -> AgentResponse:

        started = perf_counter()

        initial_state = create_initial_state(request)

        final_state = self.graph.invoke(
            initial_state,
            config={"recursion_limit": 20},
        )

        elapsed = (perf_counter() - started) * 1000

        if final_state["request"] != request:
            raise AgentExecutionError(
                "Agent execution changed the original request."
            )

        if final_state["retrieval_query"] != request.query:
            raise AgentExecutionError(
                "Agent execution changed the research question."
            )

        return self.build_response(
            final_state,
            total_time_ms=elapsed,
        )

    @classmethod
    def build_response(
        cls,
        state: AgentState,
        total_time_ms: float,
    ) -> AgentResponse:

        request = state["request"]
        routing = state["routing"]
        status = state["execution_status"]

        if routing is None:
            raise AgentExecutionError(
                "Final routing decision is missing."
            )

        sources: list[AgentSource] = []

        if status == AgentExecutionStatus.ANSWERED:

            if routing.tool == AgentTool.TEXT_RAG:

                response = state["text_response"]

                if (
                    response is None
                    or state["multimodal_response"] is not None
                ):
                    raise AgentExecutionError(
                        "Invalid final text research response."
                    )

                sources = [
                    MultimodalTextSource.model_validate(
                        source.model_dump()
                    )
                    for source in response.sources
                ]

            else:

                response = state["multimodal_response"]

                if (
                    response is None
                    or state["text_response"] is not None
                ):
                    raise AgentExecutionError(
                        "Invalid final multimodal research response."
                    )

                sources = list(response.sources)

            if (
                response.status != "answered"
                or response.question != request.query
            ):
                raise AgentExecutionError(
                    "Final research response is inconsistent."
                )

            answer = response.answer

        elif status == AgentExecutionStatus.INSUFFICIENT_EVIDENCE:
            answer = cls.INSUFFICIENT_ANSWER

        elif status == AgentExecutionStatus.FAILED:
            answer = cls.FAILED_ANSWER

        else:
            raise AgentExecutionError(
                "Research graph returned a nonterminal state."
            )

        sources.sort(key=lambda source: source.source_id)

        allowed_ids = set(request.document_ids)

        for source in sources:

            document_id = (
                source.asset.document_id
                if source.modality == "visual"
                else source.document_id
            )

            if allowed_ids and document_id not in allowed_ids:
                raise AgentExecutionError(
                    "Final evidence violates document scope."
                )

        return AgentResponse(
            question=request.query,
            answer=answer,
            status=status,
            intent=routing.intent,
            tool=routing.tool,
            routing_reason=routing.reason,
            attempts=state["attempts"],
            max_attempts=request.max_attempts,
            evidence_status=state["evidence_status"],
            sources=sources,
            cited_source_ids=[
                source.source_id
                for source in sources
            ],
            trace=state["trace"],
            total_time_ms=total_time_ms,
        )
