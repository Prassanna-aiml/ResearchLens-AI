import pytest
from pydantic import ValidationError

from app.models.agent import (
    AgentIntent,
    AgentRequest,
    AgentRoutingDecision,
    AgentTool,
    AgentTraceEvent,
)


def test_request_defaults():
    request = AgentRequest(query="Explain attention")

    assert request.document_ids == []
    assert request.top_k == 5
    assert request.visual_top_k == 3
    assert request.max_attempts == 2
    assert request.allow_visuals is True


def test_query_normalization():
    request = AgentRequest(query="  Explain attention  ")

    assert request.query == "Explain attention"


@pytest.mark.parametrize(
    "query",
    ["", " ", "\n\t", "x" * 2001],
)
def test_invalid_query(query):
    with pytest.raises(ValidationError):
        AgentRequest(query=query)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("top_k", 0),
        ("top_k", 21),
        ("visual_top_k", 0),
        ("visual_top_k", 11),
        ("max_attempts", 0),
        ("max_attempts", 4),
    ],
)
def test_invalid_limits(field, value):
    with pytest.raises(ValidationError):
        AgentRequest(
            query="Explain attention",
            **{field: value},
        )


@pytest.mark.parametrize("attempts", [1, 2, 3])
def test_valid_attempt_limits(attempts):
    request = AgentRequest(
        query="Explain attention",
        max_attempts=attempts,
    )

    assert request.max_attempts == attempts


def test_document_scope_normalization():
    request = AgentRequest(
        query="Explain attention",
        document_ids=[" doc-1 ", "doc-2", "doc-1"],
    )

    assert request.document_ids == ["doc-1", "doc-2"]


@pytest.mark.parametrize("document_id", ["", " ", "\n"])
def test_blank_document_identifier(document_id):
    with pytest.raises(ValidationError):
        AgentRequest(
            query="Explain attention",
            document_ids=[document_id],
        )


def test_document_scope_limit():
    with pytest.raises(ValidationError):
        AgentRequest(
            query="Explain attention",
            document_ids=[
                f"doc-{i}" for i in range(101)
            ],
        )


def test_request_lists_are_independent():
    first = AgentRequest(query="First")
    second = AgentRequest(query="Second")

    first.document_ids.append("doc-1")

    assert second.document_ids == []


def test_visuals_can_be_disabled():
    request = AgentRequest(
        query="Explain attention",
        allow_visuals=False,
    )

    assert request.allow_visuals is False


def test_routing_decision():
    decision = AgentRoutingDecision(
        intent=AgentIntent.VISUAL_RESEARCH,
        tool=AgentTool.MULTIMODAL_RAG,
        reason="Explicit figure reference",
    )

    assert decision.model_dump(mode="json") == {
        "intent": "visual_research",
        "tool": "multimodal_rag",
        "reason": "Explicit figure reference",
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"intent": "unknown"},
        {"tool": "unknown"},
        {"reason": ""},
    ],
)
def test_invalid_routing_decision(overrides):
    values = {
        "intent": "text_research",
        "tool": "text_rag",
        "reason": "Text question",
    }

    values.update(overrides)

    with pytest.raises(ValidationError):
        AgentRoutingDecision(**values)


def test_trace_event_defaults():
    event = AgentTraceEvent(
        sequence=1,
        node="classify",
        action="Selected text research",
    )

    assert event.duration_ms == 0.0
    assert event.attempt == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"sequence": 0},
        {"node": ""},
        {"action": ""},
        {"duration_ms": -1},
        {"duration_ms": float("nan")},
        {"duration_ms": float("inf")},
        {"attempt": -1},
        {"attempt": 4},
    ],
)
def test_invalid_trace_event(overrides):
    values = {
        "sequence": 1,
        "node": "classify",
        "action": "Selected text research",
    }

    values.update(overrides)

    with pytest.raises(ValidationError):
        AgentTraceEvent(**values)
