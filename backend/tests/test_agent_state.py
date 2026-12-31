from app.agents.state import create_initial_state
from app.models.agent import (
    AgentEvidenceStatus,
    AgentExecutionStatus,
    AgentRequest,
    AgentTraceEvent,
)


def test_initial_state_defaults():
    request = AgentRequest(query="Explain attention")
    state = create_initial_state(request)

    assert state["request"] == request
    assert state["retrieval_query"] == request.query
    assert state["routing"] is None
    assert state["attempts"] == 0

    assert (
        state["evidence_status"]
        == AgentEvidenceStatus.NOT_ASSESSED
    )

    assert (
        state["execution_status"]
        == AgentExecutionStatus.PENDING
    )

    assert state["text_response"] is None
    assert state["multimodal_response"] is None
    assert state["trace"] == []
    assert state["error"] is None


def test_original_query_is_preserved():
    request = AgentRequest(query="Explain attention")
    state = create_initial_state(request)

    state["retrieval_query"] = (
        "Scaled dot-product attention mechanism"
    )

    assert state["request"].query == "Explain attention"
    assert request.query == "Explain attention"


def test_request_is_deep_copied():
    request = AgentRequest(
        query="Explain attention",
        document_ids=["doc-1"],
    )

    state = create_initial_state(request)

    assert state["request"] is not request

    state["request"].document_ids.append("doc-2")

    assert request.document_ids == ["doc-1"]


def test_trace_is_independent():
    request = AgentRequest(query="Explain attention")

    first = create_initial_state(request)
    second = create_initial_state(request)

    first["trace"].append(
        AgentTraceEvent(
            sequence=1,
            node="initialize",
            action="Created state",
        )
    )

    assert second["trace"] == []


def test_attempts_are_independent():
    request = AgentRequest(query="Explain attention")

    first = create_initial_state(request)
    second = create_initial_state(request)

    first["attempts"] += 1

    assert first["attempts"] == 1
    assert second["attempts"] == 0


def test_document_scope_is_preserved():
    request = AgentRequest(
        query="Compare findings",
        document_ids=["doc-1", "doc-2"],
    )

    state = create_initial_state(request)

    assert state["request"].document_ids == [
        "doc-1",
        "doc-2",
    ]


def test_request_limits_are_preserved():
    request = AgentRequest(
        query="Explain Figure 1",
        top_k=10,
        visual_top_k=4,
        max_attempts=1,
        allow_visuals=False,
    )

    state = create_initial_state(request)

    assert state["request"].top_k == 10
    assert state["request"].visual_top_k == 4
    assert state["request"].max_attempts == 1
    assert state["request"].allow_visuals is False
