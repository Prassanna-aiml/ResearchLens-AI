from typing import TypedDict

from app.models.agent import (
    AgentEvidenceStatus,
    AgentExecutionStatus,
    AgentRequest,
    AgentRoutingDecision,
    AgentTraceEvent,
)
from app.models.multimodal_response import MultimodalRAGResponse
from app.models.rag import RAGResponse


class AgentState(TypedDict):
    request: AgentRequest

    retrieval_query: str

    routing: AgentRoutingDecision | None

    attempts: int

    evidence_status: AgentEvidenceStatus

    execution_status: AgentExecutionStatus

    text_response: RAGResponse | None

    multimodal_response: MultimodalRAGResponse | None

    trace: list[AgentTraceEvent]

    error: str | None


def create_initial_state(
    request: AgentRequest,
) -> AgentState:
    return {
        "request": request.model_copy(deep=True),
        "retrieval_query": request.query,
        "routing": None,
        "attempts": 0,
        "evidence_status": (
            AgentEvidenceStatus.NOT_ASSESSED
        ),
        "execution_status": (
            AgentExecutionStatus.PENDING
        ),
        "text_response": None,
        "multimodal_response": None,
        "trace": [],
        "error": None,
    }
