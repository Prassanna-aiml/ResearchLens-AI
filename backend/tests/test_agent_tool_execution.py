from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from app.agents.tool_result import ResearchToolResult
from app.agents.tools import ResearchToolExecutor
from app.models.agent import AgentRequest, AgentTool
from app.models.multimodal_response import MultimodalRAGResponse
from app.models.rag import RAGResponse


@pytest.fixture
def agent_request():
    return AgentRequest(
        query="Explain attention.",
        document_ids=["doc-1"],
        top_k=5,
        visual_top_k=3,
    )


@pytest.fixture
def text_response():
    return RAGResponse(
        question="Explain attention.",
        answer="Insufficient evidence.",
        model="test-model",
        status="insufficient_evidence",
        retrieval_strategy="reranked",
        sources=[],
        retrieved_chunks=0,
        used_chunks=0,
        retrieval_time_ms=10.0,
        generation_time_ms=0.0,
        total_time_ms=10.0,
    )


@pytest.fixture
def multimodal_response():
    return MultimodalRAGResponse(
        question="Explain attention.",
        answer="Insufficient evidence.",
        model="test-model",
        status="insufficient_evidence",
        retrieval_strategy="reranked",
        visual_strategy="dense",
        visual_enabled=True,
        sources=[],
        cited_source_ids=[],
        retrieved_text_chunks=0,
        retrieved_visual_assets=0,
        context_text_sources=0,
        context_visual_sources=0,
        used_text_sources=0,
        used_visual_sources=0,
        skipped_text_sources=0,
        skipped_visual_sources=0,
        total_image_bytes=0,
        retrieval_time_ms=10.0,
        context_time_ms=1.0,
        generation_time_ms=0.0,
        total_time_ms=11.0,
        generation_performed=False,
    )


@pytest.fixture
def services(text_response, multimodal_response):
    text = Mock()
    visual = Mock()

    text.ask.return_value = text_response
    visual.ask.return_value = multimodal_response

    return text, visual


def test_successful_text_execution(
    agent_request,
    services,
    text_response,
):
    text, visual = services

    executor = ResearchToolExecutor(
        text_service=text,
        multimodal_service=visual,
    )

    result = executor.execute(
        AgentTool.TEXT_RAG,
        agent_request,
        agent_request.query,
    )

    assert result.tool == AgentTool.TEXT_RAG
    assert result.text_response == text_response
    assert result.multimodal_response is None
    assert result.response == text_response
    assert result.execution_time_ms >= 0

    text.ask.assert_called_once()
    visual.ask.assert_not_called()


def test_successful_multimodal_execution(
    agent_request,
    services,
    multimodal_response,
):
    text, visual = services

    executor = ResearchToolExecutor(
        text_service=text,
        multimodal_service=visual,
    )

    result = executor.execute(
        AgentTool.MULTIMODAL_RAG,
        agent_request,
        agent_request.query,
    )

    assert result.tool == AgentTool.MULTIMODAL_RAG
    assert result.text_response is None
    assert result.multimodal_response == multimodal_response
    assert result.response == multimodal_response
    assert result.execution_time_ms >= 0

    visual.ask.assert_called_once()
    text.ask.assert_not_called()


@pytest.mark.parametrize(
    "tool",
    [
        AgentTool.TEXT_RAG,
        AgentTool.MULTIMODAL_RAG,
    ],
)
def test_execution_preserves_request(
    agent_request,
    services,
    tool,
):
    text, visual = services

    executor = ResearchToolExecutor(
        text_service=text,
        multimodal_service=visual,
    )

    original = agent_request.model_dump()

    executor.execute(
        tool,
        agent_request,
        agent_request.query,
        top_k=10,
    )

    assert agent_request.model_dump() == original

    service = (
        text
        if tool == AgentTool.TEXT_RAG
        else visual
    )

    adapted = service.ask.call_args.args[0]

    assert adapted.top_k == 10
    assert adapted.query == agent_request.query
    assert adapted.document_ids == ["doc-1"]
    assert adapted.retrieval_strategy == "reranked"


def test_text_result_accessor(text_response):
    result = ResearchToolResult(
        tool=AgentTool.TEXT_RAG,
        text_response=text_response,
        execution_time_ms=1.0,
    )

    assert result.response == text_response


def test_multimodal_result_accessor(multimodal_response):
    result = ResearchToolResult(
        tool=AgentTool.MULTIMODAL_RAG,
        multimodal_response=multimodal_response,
        execution_time_ms=1.0,
    )

    assert result.response == multimodal_response


def test_text_tool_rejects_multimodal_response(
    multimodal_response,
):
    with pytest.raises(ValidationError):
        ResearchToolResult(
            tool=AgentTool.TEXT_RAG,
            multimodal_response=multimodal_response,
            execution_time_ms=1.0,
        )


def test_multimodal_tool_rejects_text_response(
    text_response,
):
    with pytest.raises(ValidationError):
        ResearchToolResult(
            tool=AgentTool.MULTIMODAL_RAG,
            text_response=text_response,
            execution_time_ms=1.0,
        )


@pytest.mark.parametrize(
    "tool",
    [
        AgentTool.TEXT_RAG,
        AgentTool.MULTIMODAL_RAG,
    ],
)
def test_both_responses_rejected(
    tool,
    text_response,
    multimodal_response,
):
    with pytest.raises(ValidationError):
        ResearchToolResult(
            tool=tool,
            text_response=text_response,
            multimodal_response=multimodal_response,
            execution_time_ms=1.0,
        )


def test_defensive_response_accessor():
    result = ResearchToolResult.model_construct(
        tool=AgentTool.TEXT_RAG,
        text_response=None,
        multimodal_response=None,
        execution_time_ms=0.0,
    )

    with pytest.raises(
        RuntimeError,
        match="unavailable",
    ):
        _ = result.response
