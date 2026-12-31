from unittest.mock import Mock

import pytest

from app.agents.adaptive_nodes import AdaptiveResearchNodes
from app.agents.graph import build_research_graph
from app.agents.state import create_initial_state
from app.agents.tool_result import ResearchToolResult
from app.models.agent import (
    AgentEvidenceStatus,
    AgentExecutionStatus,
    AgentRequest,
    AgentTool,
)
from app.models.rag import RAGResponse, RAGSource

QUERY = "Explain positional encoding."


def make_result(
    status="answered",
    document_id="doc-1",
):
    sources = []

    if status == "answered":
        sources = [
            RAGSource(
                source_id=1,
                chunk_id="chunk-1",
                document_id=document_id,
                filename="research.pdf",
                page_number=5,
                text="Positional encoding represents token positions.",
                score=0.9,
                citation="research.pdf, page 5",
            )
        ]

    answer = (
        "Positional encoding represents token positions [1]."
        if status == "answered"
        else "Research answer unavailable."
    )

    return ResearchToolResult(
        tool=AgentTool.TEXT_RAG,
        text_response=RAGResponse(
            question=QUERY,
            answer=answer,
            model="test-model",
            status=status,
            retrieval_strategy="reranked",
            sources=sources,
            retrieved_chunks=len(sources),
            used_chunks=len(sources),
        ),
        execution_time_ms=10.0,
    )


def run_graph(
    results,
    top_k=5,
    max_attempts=3,
):
    executor = Mock()
    executor.execute.side_effect = results

    nodes = AdaptiveResearchNodes(
        executor=executor,
    )

    graph = build_research_graph(nodes)

    request = AgentRequest(
        query=QUERY,
        document_ids=["doc-1"],
        top_k=top_k,
        max_attempts=max_attempts,
    )

    result = graph.invoke(
        create_initial_state(request),
        config={"recursion_limit": 25},
    )

    return result, executor


def test_first_attempt_success():
    result, executor = run_graph(
        [make_result()]
    )

    assert result["attempts"] == 1
    assert result["execution_status"] == AgentExecutionStatus.ANSWERED
    assert result["evidence_status"] == AgentEvidenceStatus.SUFFICIENT
    assert result["text_response"] is not None

    executor.execute.assert_called_once()


def test_second_attempt_success():
    result, executor = run_graph(
        [
            make_result("insufficient_evidence"),
            make_result(),
        ]
    )

    assert result["attempts"] == 2
    assert result["execution_status"] == AgentExecutionStatus.ANSWERED

    calls = executor.execute.call_args_list

    assert calls[0].kwargs["top_k"] == 5
    assert calls[1].kwargs["top_k"] == 10


def test_third_attempt_success():
    result, executor = run_graph(
        [
            make_result("insufficient_evidence"),
            make_result("insufficient_evidence"),
            make_result(),
        ]
    )

    assert result["attempts"] == 3
    assert result["execution_status"] == AgentExecutionStatus.ANSWERED

    assert [
        call.kwargs["top_k"]
        for call in executor.execute.call_args_list
    ] == [5, 10, 20]


def test_attempt_budget_exhaustion():
    result, executor = run_graph(
        [
            make_result("insufficient_evidence"),
            make_result("insufficient_evidence"),
        ],
        max_attempts=2,
    )

    assert result["attempts"] == 2
    assert (
        result["execution_status"]
        == AgentExecutionStatus.INSUFFICIENT_EVIDENCE
    )

    assert result["text_response"] is None
    assert result["multimodal_response"] is None
    assert executor.execute.call_count == 2


def test_retrieval_limit_prevents_retry():
    result, executor = run_graph(
        [make_result("insufficient_evidence")],
        top_k=20,
    )

    assert result["attempts"] == 1
    assert (
        result["execution_status"]
        == AgentExecutionStatus.INSUFFICIENT_EVIDENCE
    )

    executor.execute.assert_called_once()


def test_invalid_citations_prevent_retry():
    result, executor = run_graph(
        [make_result("invalid_citations")]
    )

    assert result["attempts"] == 1
    assert result["execution_status"] == AgentExecutionStatus.FAILED
    assert result["evidence_status"] == AgentEvidenceStatus.INVALID
    assert result["text_response"] is None
    assert result["error"] is not None

    executor.execute.assert_called_once()


def test_document_scope_violation():
    result, executor = run_graph(
        [make_result(document_id="other-doc")]
    )

    assert result["execution_status"] == AgentExecutionStatus.FAILED
    assert result["text_response"] is None

    executor.execute.assert_called_once()


def test_single_attempt_budget():
    result, executor = run_graph(
        [make_result("insufficient_evidence")],
        max_attempts=1,
    )

    assert result["attempts"] == 1
    assert (
        result["execution_status"]
        == AgentExecutionStatus.INSUFFICIENT_EVIDENCE
    )

    executor.execute.assert_called_once()


def test_trace_sequence():
    result, _ = run_graph(
        [
            make_result("insufficient_evidence"),
            make_result(),
        ]
    )

    trace = result["trace"]

    assert [event.node for event in trace] == [
        "classify",
        "execute_text",
        "assess_evidence",
        "correct_retrieval",
        "execute_text",
        "assess_evidence",
        "finalize",
    ]

    assert [event.sequence for event in trace] == list(
        range(1, 8)
    )

    assert [event.attempt for event in trace] == [
        0, 1, 1, 1, 2, 2, 2
    ]


def test_request_preserved_across_retries():
    result, executor = run_graph(
        [
            make_result("insufficient_evidence"),
            make_result(),
        ]
    )

    assert result["request"].query == QUERY
    assert result["request"].top_k == 5
    assert result["request"].document_ids == ["doc-1"]

    for call in executor.execute.call_args_list:
        request = call.kwargs["request"]

        assert request.document_ids == ["doc-1"]
        assert call.kwargs["retrieval_query"] == QUERY


def test_infrastructure_exception_propagates():
    with pytest.raises(
        RuntimeError,
        match="Service unavailable",
    ):
        run_graph(
            [RuntimeError("Service unavailable")]
        )


def test_graph_contains_adaptive_nodes():
    graph = build_research_graph(
        AdaptiveResearchNodes(executor=Mock())
    )

    nodes = graph.get_graph().nodes

    assert "classify" in nodes
    assert "execute_text" in nodes
    assert "execute_multimodal" in nodes
    assert "assess_evidence" in nodes
    assert "correct_retrieval" in nodes
    assert "finalize" in nodes
