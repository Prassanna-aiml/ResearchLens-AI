import pytest

from app.agents.evidence_assessor import ResearchEvidenceAssessor
from app.agents.intent_classifier import ResearchIntentClassifier
from app.agents.state import create_initial_state
from app.models.agent import AgentEvidenceStatus, AgentRequest
from app.models.multimodal_context import (
    MultimodalTextSource,
    MultimodalVisualSource,
)
from app.models.multimodal_response import MultimodalRAGResponse
from app.models.rag import RAGResponse
from app.models.visual import VisualType

DOC_ID = "d" * 64
QUERY = "Using Figures 1 and 2, explain attention."


@pytest.fixture
def assessor():
    return ResearchEvidenceAssessor()


@pytest.fixture
def state():
    request = AgentRequest(
        query=QUERY,
        document_ids=[DOC_ID],
    )

    state = create_initial_state(request)

    state["routing"] = (
        ResearchIntentClassifier().classify(request)
    )

    state["attempts"] = 1

    return state


@pytest.fixture
def make_visual(visual_asset_factory):
    def create(
        number=1,
        source_id=1,
        document_id=DOC_ID,
        visual_type=VisualType.FIGURE,
    ):
        asset = visual_asset_factory(
            number=number,
            document_id=document_id,
            visual_type=visual_type,
            label=f"{visual_type.value.title()} {number}",
        )

        return MultimodalVisualSource(
            source_id=source_id,
            asset=asset,
            retrieval_strategy="dense",
            retrieval_rank=source_id,
            retrieval_score=None,
            exact_reference=True,
            citation=f"research.pdf, {asset.label}",
        )

    return create


def make_text(source_id=1, document_id=DOC_ID):
    return MultimodalTextSource(
        source_id=source_id,
        chunk_id="chunk-1",
        document_id=document_id,
        filename="research.pdf",
        page_number=3,
        text="Attention computes weighted representations.",
        score=0.9,
        citation="research.pdf, page 3",
    )


def make_response(
    sources,
    question=QUERY,
    status="answered",
):
    text_count = sum(
        source.modality == "text"
        for source in sources
    )

    visual_count = sum(
        source.modality == "visual"
        for source in sources
    )

    image_bytes = sum(
        source.asset.size_bytes
        for source in sources
        if source.modality == "visual"
    )

    citations = "".join(
        f"[{source.source_id}]"
        for source in sources
    )

    return MultimodalRAGResponse(
        question=question,
        answer=(
            f"Research explanation {citations}."
            if status == "answered"
            else "Research answer unavailable."
        ),
        model="test-model",
        status=status,
        retrieval_strategy="reranked",
        visual_strategy="dense",
        visual_enabled=True,
        sources=sources,
        cited_source_ids=[
            source.source_id
            for source in sources
        ],
        retrieved_text_chunks=text_count,
        retrieved_visual_assets=visual_count,
        context_text_sources=text_count,
        context_visual_sources=visual_count,
        used_text_sources=text_count,
        used_visual_sources=visual_count,
        skipped_text_sources=0,
        skipped_visual_sources=0,
        total_image_bytes=image_bytes,
        retrieval_time_ms=10.0,
        context_time_ms=1.0,
        generation_time_ms=5.0,
        total_time_ms=16.0,
        generation_performed=True,
    )


def test_all_requested_figures_cited(
    assessor,
    state,
    make_visual,
):
    state["multimodal_response"] = make_response(
        [
            make_text(source_id=1),
            make_visual(1, source_id=2),
            make_visual(2, source_id=3),
        ]
    )

    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.SUFFICIENT


@pytest.mark.parametrize("number", [1, 2, 5])
def test_missing_requested_figures(
    assessor,
    state,
    make_visual,
    number,
):
    state["multimodal_response"] = make_response(
        [make_visual(number)]
    )

    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.INSUFFICIENT
    assert "missing" in result.reason


def test_text_only_evidence_rejected(assessor, state):
    state["multimodal_response"] = make_response(
        [make_text()]
    )

    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.INSUFFICIENT
    assert "No visual evidence" in result.reason


def test_visual_document_scope_violation(
    assessor,
    state,
    make_visual,
):
    state["multimodal_response"] = make_response(
        [
            make_visual(1, source_id=1),
            make_visual(
                2,
                source_id=2,
                document_id="e" * 64,
            ),
        ]
    )

    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.INVALID


def test_text_document_scope_violation(
    assessor,
    state,
    make_visual,
):
    state["multimodal_response"] = make_response(
        [
            make_text(
                source_id=1,
                document_id="e" * 64,
            ),
            make_visual(1, source_id=2),
            make_visual(2, source_id=3),
        ]
    )

    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.INVALID


def test_wrong_visual_type(
    assessor,
    state,
    make_visual,
):
    state["multimodal_response"] = make_response(
        [
            make_visual(1, source_id=1),
            make_visual(
                2,
                source_id=2,
                visual_type=VisualType.TABLE,
            ),
        ]
    )

    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.INSUFFICIENT
    assert "Figure 2" in result.reason


def test_missing_multimodal_response(assessor, state):
    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.INVALID


def test_unexpected_text_response(assessor, state):
    state["text_response"] = RAGResponse(
        question=QUERY,
        answer="Insufficient evidence.",
        model="test-model",
        status="insufficient_evidence",
    )

    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.INVALID
    assert "Unexpected text response" in result.reason


def test_multimodal_abstention(assessor, state):
    state["multimodal_response"] = make_response(
        [],
        status="insufficient_evidence",
    )

    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.INSUFFICIENT


def test_multimodal_invalid_citations(assessor, state):
    state["multimodal_response"] = make_response(
        [],
        status="invalid_citations",
    )

    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.INVALID


def test_wrong_multimodal_question(
    assessor,
    state,
    make_visual,
):
    state["multimodal_response"] = make_response(
        [make_visual()],
        question="Explain convolution.",
    )

    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.INVALID


def test_generic_visual_question(
    assessor,
    make_visual,
):
    query = "Explain the architecture diagram."

    request = AgentRequest(
        query=query,
        document_ids=[DOC_ID],
    )

    state = create_initial_state(request)

    state["routing"] = (
        ResearchIntentClassifier().classify(request)
    )

    state["multimodal_response"] = make_response(
        [make_visual()],
        question=query,
    )

    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.SUFFICIENT


def test_explicit_table_reference(
    assessor,
    make_visual,
):
    query = "Explain Table 2."

    request = AgentRequest(
        query=query,
        document_ids=[DOC_ID],
    )

    state = create_initial_state(request)

    state["routing"] = (
        ResearchIntentClassifier().classify(request)
    )

    state["multimodal_response"] = make_response(
        [
            make_visual(
                2,
                visual_type=VisualType.TABLE,
            )
        ],
        question=query,
    )

    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.SUFFICIENT


def test_multimodal_graph_success(make_visual):
    from unittest.mock import Mock

    from app.agents.adaptive_nodes import AdaptiveResearchNodes
    from app.agents.graph import build_research_graph
    from app.agents.tool_result import ResearchToolResult
    from app.models.agent import AgentExecutionStatus, AgentTool

    response = make_response(
        [
            make_visual(1, source_id=1),
            make_visual(2, source_id=2),
        ]
    )

    executor = Mock()

    executor.execute.return_value = ResearchToolResult(
        tool=AgentTool.MULTIMODAL_RAG,
        multimodal_response=response,
        execution_time_ms=10.0,
    )

    graph = build_research_graph(
        AdaptiveResearchNodes(executor=executor)
    )

    request = AgentRequest(
        query=QUERY,
        document_ids=[DOC_ID],
    )

    result = graph.invoke(
        create_initial_state(request),
        config={"recursion_limit": 25},
    )

    assert result["attempts"] == 1
    assert result["execution_status"] == AgentExecutionStatus.ANSWERED
    assert result["multimodal_response"] == response
    assert result["text_response"] is None

    assert [
        event.node
        for event in result["trace"]
    ] == [
        "classify",
        "execute_multimodal",
        "assess_evidence",
        "finalize",
    ]

    executor.execute.assert_called_once()


def test_multimodal_graph_corrective_retry(make_visual):
    from unittest.mock import Mock

    from app.agents.adaptive_nodes import AdaptiveResearchNodes
    from app.agents.graph import build_research_graph
    from app.agents.tool_result import ResearchToolResult
    from app.models.agent import AgentExecutionStatus, AgentTool

    incomplete = make_response(
        [make_visual(1)]
    )

    complete = make_response(
        [
            make_visual(1, source_id=1),
            make_visual(2, source_id=2),
        ]
    )

    executor = Mock()

    executor.execute.side_effect = [
        ResearchToolResult(
            tool=AgentTool.MULTIMODAL_RAG,
            multimodal_response=response,
            execution_time_ms=10.0,
        )
        for response in [incomplete, complete]
    ]

    graph = build_research_graph(
        AdaptiveResearchNodes(executor=executor)
    )

    request = AgentRequest(
        query=QUERY,
        document_ids=[DOC_ID],
        max_attempts=2,
    )

    result = graph.invoke(
        create_initial_state(request),
        config={"recursion_limit": 25},
    )

    assert result["attempts"] == 2
    assert result["execution_status"] == AgentExecutionStatus.ANSWERED
    assert result["multimodal_response"] == complete

    assert executor.execute.call_count == 2

    assert [
        call.kwargs["top_k"]
        for call in executor.execute.call_args_list
    ] == [5, 10]

    assert [
        call.kwargs["visual_strategy"]
        for call in executor.execute.call_args_list
    ] == ["dense", "hybrid_rrf"]

    assert all(
        call.kwargs["retrieval_query"] == QUERY
        for call in executor.execute.call_args_list
    )

    assert all(
        call.kwargs["request"].document_ids == [DOC_ID]
        for call in executor.execute.call_args_list
    )

    assert [
        event.node
        for event in result["trace"]
    ] == [
        "classify",
        "execute_multimodal",
        "assess_evidence",
        "correct_retrieval",
        "execute_multimodal",
        "assess_evidence",
        "finalize",
    ]


def test_multimodal_graph_safe_abstention(make_visual):
    from unittest.mock import Mock

    from app.agents.adaptive_nodes import AdaptiveResearchNodes
    from app.agents.graph import build_research_graph
    from app.agents.tool_result import ResearchToolResult
    from app.models.agent import AgentExecutionStatus, AgentTool

    incomplete = make_response(
        [make_visual(1)]
    )

    executor = Mock()

    executor.execute.return_value = ResearchToolResult(
        tool=AgentTool.MULTIMODAL_RAG,
        multimodal_response=incomplete,
        execution_time_ms=10.0,
    )

    graph = build_research_graph(
        AdaptiveResearchNodes(executor=executor)
    )

    request = AgentRequest(
        query=QUERY,
        document_ids=[DOC_ID],
        max_attempts=2,
    )

    result = graph.invoke(
        create_initial_state(request),
        config={"recursion_limit": 25},
    )

    assert result["attempts"] == 2

    assert (
        result["execution_status"]
        == AgentExecutionStatus.INSUFFICIENT_EVIDENCE
    )

    assert result["multimodal_response"] is None
    assert result["text_response"] is None
    assert executor.execute.call_count == 2


def make_multimodal_agent_service(*responses):
    from unittest.mock import Mock

    from app.agents.adaptive_nodes import AdaptiveResearchNodes
    from app.agents.graph import build_research_graph
    from app.agents.tool_result import ResearchToolResult
    from app.models.agent import AgentTool
    from app.services.agent_service import ResearchAgentService

    executor = Mock()

    executor.execute.side_effect = [
        ResearchToolResult(
            tool=AgentTool.MULTIMODAL_RAG,
            multimodal_response=response,
            execution_time_ms=10.0,
        )
        for response in responses
    ]

    graph = build_research_graph(
        AdaptiveResearchNodes(executor=executor)
    )

    return ResearchAgentService(graph=graph), executor


def make_agent_request(**overrides):
    payload = {
        "query": QUERY,
        "document_ids": [DOC_ID],
    }

    payload.update(overrides)

    return AgentRequest(**payload)


def test_multimodal_service_success(make_visual):
    response = make_response(
        [
            make_text(source_id=1),
            make_visual(1, source_id=2),
            make_visual(2, source_id=3),
        ]
    )

    service, executor = make_multimodal_agent_service(
        response
    )

    result = service.ask(make_agent_request())

    assert result.status == "answered"
    assert result.tool == "multimodal_rag"
    assert result.attempts == 1
    assert result.cited_source_ids == [1, 2, 3]

    assert [
        source.modality
        for source in result.sources
    ] == ["text", "visual", "visual"]

    assert [
        source.asset.label
        for source in result.sources
        if source.modality == "visual"
    ] == ["Figure 1", "Figure 2"]

    executor.execute.assert_called_once()


def test_multimodal_service_corrective_retry(make_visual):
    incomplete = make_response(
        [make_visual(1)]
    )

    complete = make_response(
        [
            make_visual(1, source_id=1),
            make_visual(2, source_id=2),
        ]
    )

    service, executor = make_multimodal_agent_service(
        incomplete,
        complete,
    )

    result = service.ask(make_agent_request())

    assert result.status == "answered"
    assert result.attempts == 2
    assert result.cited_source_ids == [1, 2]

    assert [
        call.kwargs["visual_strategy"]
        for call in executor.execute.call_args_list
    ] == ["dense", "hybrid_rrf"]


def test_multimodal_service_safe_abstention(make_visual):
    incomplete = make_response(
        [make_visual(1)]
    )

    service, _ = make_multimodal_agent_service(
        incomplete,
        incomplete,
    )

    result = service.ask(make_agent_request())

    assert result.status == "insufficient_evidence"
    assert result.attempts == 2
    assert result.sources == []
    assert result.cited_source_ids == []
    assert result.answer == service.INSUFFICIENT_ANSWER


def test_multimodal_service_invalid_citations():
    response = make_response(
        [],
        status="invalid_citations",
    )

    service, executor = make_multimodal_agent_service(
        response
    )

    result = service.ask(make_agent_request())

    assert result.status == "failed"
    assert result.sources == []
    assert result.answer == service.FAILED_ANSWER
    assert executor.execute.call_count == 1


def test_missing_final_multimodal_response(make_visual):
    from app.services.agent_service import AgentExecutionError

    response = make_response(
        [
            make_visual(1, source_id=1),
            make_visual(2, source_id=2),
        ]
    )

    service, _ = make_multimodal_agent_service(response)

    state = service.graph.invoke(
        create_initial_state(make_agent_request())
    )

    state["multimodal_response"] = None

    with pytest.raises(
        AgentExecutionError,
        match="Invalid final multimodal",
    ):
        service.build_response(
            state,
            total_time_ms=0,
        )


def test_inconsistent_final_multimodal_question(make_visual):
    from app.services.agent_service import AgentExecutionError

    response = make_response(
        [
            make_visual(1, source_id=1),
            make_visual(2, source_id=2),
        ]
    )

    service, _ = make_multimodal_agent_service(response)

    state = service.graph.invoke(
        create_initial_state(make_agent_request())
    )

    state["multimodal_response"] = response.model_copy(
        update={"question": "Different question."}
    )

    with pytest.raises(
        AgentExecutionError,
        match="Final research response is inconsistent",
    ):
        service.build_response(
            state,
            total_time_ms=0,
        )


def test_final_multimodal_document_scope(make_visual):
    from app.services.agent_service import AgentExecutionError

    response = make_response(
        [
            make_visual(1, source_id=1),
            make_visual(2, source_id=2),
        ]
    )

    service, _ = make_multimodal_agent_service(response)

    state = service.graph.invoke(
        create_initial_state(make_agent_request())
    )

    state["multimodal_response"] = make_response(
        [
            make_visual(
                1,
                source_id=1,
                document_id="e" * 64,
            ),
            make_visual(2, source_id=2),
        ]
    )

    with pytest.raises(
        AgentExecutionError,
        match="Final evidence violates document scope",
    ):
        service.build_response(
            state,
            total_time_ms=0,
        )
