from unittest.mock import Mock

import pytest

from app.agents.nodes import ResearchAgentNodes
from app.agents.state import create_initial_state
from app.agents.tool_result import ResearchToolResult
from app.models.agent import (
    AgentEvidenceStatus,
    AgentExecutionStatus,
    AgentRequest,
    AgentTool,
)
from app.models.rag import RAGResponse


@pytest.fixture
def nodes():
    return ResearchAgentNodes(executor=Mock())


@pytest.fixture
def state():
    return create_initial_state(
        AgentRequest(
            query="Explain positional encoding.",
            document_ids=["doc-1"],
        )
    )


@pytest.fixture
def text_result():
    return ResearchToolResult(
        tool=AgentTool.TEXT_RAG,
        text_response=RAGResponse(
            question="Explain positional encoding.",
            answer="Insufficient evidence.",
            model="test-model",
            status="insufficient_evidence",
            retrieval_strategy="reranked",
        ),
        execution_time_ms=10.0,
    )


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Explain attention.", AgentTool.TEXT_RAG),
        ("Explain Figure 1.", AgentTool.MULTIMODAL_RAG),
        ("Explain Table 2.", AgentTool.MULTIMODAL_RAG),
        ("Explain graph theory.", AgentTool.TEXT_RAG),
    ],
)
def test_classification(nodes, query, expected):
    state = create_initial_state(
        AgentRequest(query=query)
    )

    update = nodes.classify(state)

    assert update["routing"].tool == expected
    assert (
        update["execution_status"]
        == AgentExecutionStatus.RUNNING
    )
    assert len(update["trace"]) == 1
    assert update["trace"][0].sequence == 1
    assert update["trace"][0].node == "classify"
    assert update["trace"][0].attempt == 0

    assert state["routing"] is None
    assert state["trace"] == []

    nodes.executor.execute.assert_not_called()


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Explain attention.", "execute_text"),
        ("Explain Figure 1.", "execute_multimodal"),
    ],
)
def test_conditional_routing(nodes, query, expected):
    state = create_initial_state(
        AgentRequest(query=query)
    )

    state.update(nodes.classify(state))

    assert nodes.route(state) == expected


def test_missing_routing_rejected(nodes, state):
    with pytest.raises(RuntimeError, match="unavailable"):
        nodes.route(state)


@pytest.mark.parametrize(
    ("initial", "attempts", "expected"),
    [
        (5, 0, 5),
        (5, 1, 10),
        (5, 2, 20),
        (15, 1, 20),
        (20, 2, 20),
        (1, 2, 4),
    ],
)
def test_effective_top_k(
    nodes,
    initial,
    attempts,
    expected,
):
    state = create_initial_state(
        AgentRequest(
            query="Explain attention.",
            top_k=initial,
        )
    )

    state["attempts"] = attempts

    assert nodes.effective_top_k(state) == expected


def test_text_execution(nodes, state, text_result):
    state.update(nodes.classify(state))

    nodes.executor.execute.return_value = text_result

    update = nodes.execute_text(state)

    assert update["attempts"] == 1
    assert update["text_response"] == text_result.text_response
    assert update["multimodal_response"] is None
    assert (
        update["evidence_status"]
        == AgentEvidenceStatus.NOT_ASSESSED
    )

    assert len(update["trace"]) == 2
    assert update["trace"][-1].sequence == 2
    assert update["trace"][-1].attempt == 1

    nodes.executor.execute.assert_called_once_with(
        tool=AgentTool.TEXT_RAG,
        request=state["request"],
        retrieval_query=state["retrieval_query"],
        top_k=5,
    )


def test_execution_does_not_mutate_state(
    nodes,
    state,
    text_result,
):
    state.update(nodes.classify(state))

    nodes.executor.execute.return_value = text_result

    nodes.execute_text(state)

    assert state["attempts"] == 0
    assert state["text_response"] is None
    assert len(state["trace"]) == 1


def test_second_attempt_expands_retrieval(
    nodes,
    state,
    text_result,
):
    state.update(nodes.classify(state))

    nodes.executor.execute.return_value = text_result

    state.update(nodes.execute_text(state))
    state.update(nodes.execute_text(state))

    assert state["attempts"] == 2

    calls = nodes.executor.execute.call_args_list

    assert calls[0].kwargs["top_k"] == 5
    assert calls[1].kwargs["top_k"] == 10
    assert state["request"].top_k == 5

    assert [
        event.sequence
        for event in state["trace"]
    ] == [1, 2, 3]


def test_attempt_budget_enforced(nodes, state):
    state.update(nodes.classify(state))

    state["attempts"] = state["request"].max_attempts

    with pytest.raises(RuntimeError, match="budget"):
        nodes.execute_text(state)

    nodes.executor.execute.assert_not_called()


def test_wrong_tool_rejected(nodes, state):
    state.update(nodes.classify(state))

    with pytest.raises(RuntimeError, match="routing"):
        nodes.execute_multimodal(state)

    nodes.executor.execute.assert_not_called()


def test_execution_without_classification(nodes, state):
    with pytest.raises(RuntimeError, match="routing"):
        nodes.execute_text(state)

    nodes.executor.execute.assert_not_called()


def test_tool_exception_propagates(nodes, state):
    state.update(nodes.classify(state))

    nodes.executor.execute.side_effect = RuntimeError(
        "Service unavailable"
    )

    with pytest.raises(RuntimeError, match="unavailable"):
        nodes.execute_text(state)


def test_visual_permission_respected(nodes):
    state = create_initial_state(
        AgentRequest(
            query="Explain Figure 1.",
            allow_visuals=False,
        )
    )

    state.update(nodes.classify(state))

    assert nodes.route(state) == "execute_text"


def test_trace_append_is_independent(nodes, state):
    trace = nodes.append_trace(
        state,
        node="test",
        action="Test event.",
    )

    assert len(trace) == 1
    assert state["trace"] == []
    assert trace[0].sequence == 1
    assert trace[0].duration_ms == 0.0
