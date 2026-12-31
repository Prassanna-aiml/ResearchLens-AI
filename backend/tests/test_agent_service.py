from unittest.mock import Mock

import pytest

from app.agents.adaptive_nodes import AdaptiveResearchNodes
from app.agents.graph import build_research_graph
from app.agents.state import create_initial_state
from app.agents.tool_result import ResearchToolResult
from app.models.agent import (
    AgentExecutionStatus,
    AgentRequest,
    AgentTool,
)
from app.models.rag import RAGResponse, RAGSource
from app.services.agent_service import (
    AgentExecutionError,
    ResearchAgentService,
)

QUESTION = "Explain attention."


def make_request(**overrides):
    payload = {
        "query": QUESTION,
        "document_ids": ["doc-1"],
    }
    payload.update(overrides)
    return AgentRequest(**payload)


def make_result(
    status="answered",
    question=QUESTION,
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
                page_number=3,
                text="Attention combines relevant information.",
                score=0.85,
                citation="research.pdf, page 3",
            )
        ]

    response = RAGResponse(
        question=question,
        answer=(
            "Attention combines information [1]."
            if status == "answered"
            else "Unaccepted research content."
        ),
        model="offline-test-model",
        status=status,
        sources=sources,
        retrieved_chunks=len(sources),
        used_chunks=len(sources),
    )

    return ResearchToolResult(
        tool=AgentTool.TEXT_RAG,
        text_response=response,
        execution_time_ms=0,
    )


def make_service(*results):
    executor = Mock()
    executor.execute.side_effect = list(results)

    graph = build_research_graph(
        AdaptiveResearchNodes(executor=executor)
    )

    return ResearchAgentService(graph=graph), executor


def test_successful_research():
    service, executor = make_service(make_result())

    response = service.ask(make_request())

    assert response.status == "answered"
    assert response.attempts == 1
    assert response.cited_source_ids == [1]
    assert response.sources[0].modality == "text"
    assert executor.execute.call_count == 1


def test_success_after_corrective_retrieval():
    service, executor = make_service(
        make_result("insufficient_evidence"),
        make_result(),
    )

    response = service.ask(make_request())

    assert response.status == "answered"
    assert response.attempts == 2
    assert executor.execute.call_count == 2
    assert any(
        event.node == "correct_retrieval"
        for event in response.trace
    )


def test_insufficient_evidence_is_sanitized():
    service, _ = make_service(
        make_result("insufficient_evidence"),
        make_result("insufficient_evidence"),
    )

    response = service.ask(make_request())

    assert response.status == "insufficient_evidence"
    assert response.answer == service.INSUFFICIENT_ANSWER
    assert response.sources == []
    assert response.cited_source_ids == []
    assert response.attempts == 2


def test_invalid_citations_are_sanitized():
    service, executor = make_service(
        make_result("invalid_citations")
    )

    response = service.ask(make_request())

    assert response.status == "failed"
    assert response.answer == service.FAILED_ANSWER
    assert response.sources == []
    assert executor.execute.call_count == 1


def test_document_scope_violation():
    service, _ = make_service(
        make_result(document_id="unauthorized-doc")
    )

    response = service.ask(make_request())

    assert response.status == "failed"
    assert response.sources == []


def test_question_mismatch_rejected():
    service, _ = make_service(
        make_result(question="Different question.")
    )

    response = service.ask(make_request())

    assert response.status == "failed"
    assert response.sources == []


def test_original_request_preserved():
    service, _ = make_service(make_result())

    request = make_request()
    original = request.model_copy(deep=True)

    service.ask(request)

    assert request == original


def test_independent_sequential_requests():
    service, _ = make_service(
        make_result(),
        make_result("invalid_citations"),
    )

    first = service.ask(make_request())
    second = service.ask(make_request())

    assert first.status == "answered"
    assert second.status == "failed"
    assert second.sources == []
    assert first.trace[0].sequence == 1
    assert second.trace[0].sequence == 1


def test_infrastructure_error_propagates():
    executor = Mock()
    executor.execute.side_effect = ConnectionError(
        "Vector database unavailable"
    )

    service = ResearchAgentService(
        graph=build_research_graph(
            AdaptiveResearchNodes(executor=executor)
        )
    )

    with pytest.raises(ConnectionError):
        service.ask(make_request())


def test_missing_routing_rejected():
    state = create_initial_state(make_request())

    with pytest.raises(
        AgentExecutionError,
        match="routing decision",
    ):
        ResearchAgentService.build_response(
            state,
            total_time_ms=0,
        )


def test_changed_retrieval_query_rejected():
    request = make_request()
    state = create_initial_state(request)
    state["retrieval_query"] = "Changed question."

    graph = Mock()
    graph.invoke.return_value = state

    service = ResearchAgentService(graph=graph)

    with pytest.raises(
        AgentExecutionError,
        match="changed the research question",
    ):
        service.ask(request)


def test_changed_request_rejected():
    request = make_request()

    state = create_initial_state(
        make_request(query="Changed question.")
    )

    graph = Mock()
    graph.invoke.return_value = state

    service = ResearchAgentService(graph=graph)

    with pytest.raises(
        AgentExecutionError,
        match="changed the original request",
    ):
        service.ask(request)


def test_nonterminal_state_rejected():
    service, _ = make_service(make_result())

    state = service.graph.invoke(
        create_initial_state(make_request())
    )

    state["execution_status"] = AgentExecutionStatus.RUNNING

    with pytest.raises(
        AgentExecutionError,
        match="nonterminal state",
    ):
        ResearchAgentService.build_response(
            state,
            total_time_ms=0,
        )


def test_missing_final_response_rejected():
    service, _ = make_service(make_result())

    state = service.graph.invoke(
        create_initial_state(make_request())
    )

    state["text_response"] = None

    with pytest.raises(
        AgentExecutionError,
        match="Invalid final text",
    ):
        ResearchAgentService.build_response(
            state,
            total_time_ms=0,
        )
