from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from app.agents.tool_result import ResearchToolResult
from app.agents.tools import ResearchToolExecutor
from app.models.agent import AgentRequest, AgentTool


@pytest.fixture
def request_model():
    return AgentRequest(
        query="Explain attention.",
        document_ids=["doc-1", "doc-2"],
        top_k=5,
        visual_top_k=3,
    )


@pytest.fixture
def executor():
    return ResearchToolExecutor(
        text_service=Mock(),
        multimodal_service=Mock(),
    )


def test_text_request_mapping(executor, request_model):
    result = executor.build_text_request(
        request_model,
        request_model.query,
    )

    assert result.query == request_model.query
    assert result.document_ids == ["doc-1", "doc-2"]
    assert result.top_k == 5
    assert result.retrieval_strategy == "reranked"


def test_multimodal_request_mapping(executor, request_model):
    result = executor.build_multimodal_request(
        request_model,
        request_model.query,
    )

    assert result.query == request_model.query
    assert result.document_ids == ["doc-1", "doc-2"]
    assert result.top_k == 5
    assert result.visual_top_k == 3
    assert result.include_visuals is True
    assert result.retrieval_strategy == "reranked"
    assert result.visual_strategy == "dense"


@pytest.mark.parametrize(
    "builder",
    [
        "build_text_request",
        "build_multimodal_request",
    ],
)
def test_top_k_override(executor, request_model, builder):
    result = getattr(executor, builder)(
        request_model,
        request_model.query,
        top_k=10,
    )

    assert result.top_k == 10
    assert request_model.top_k == 5


@pytest.mark.parametrize(
    "builder",
    [
        "build_text_request",
        "build_multimodal_request",
    ],
)
def test_retrieval_query_override(
    executor,
    request_model,
    builder,
):
    result = getattr(executor, builder)(
        request_model,
        "Scaled dot-product attention",
    )

    assert result.query == "Scaled dot-product attention"
    assert request_model.query == "Explain attention."


@pytest.mark.parametrize(
    "builder",
    [
        "build_text_request",
        "build_multimodal_request",
    ],
)
def test_document_scope_is_independent(
    executor,
    request_model,
    builder,
):
    result = getattr(executor, builder)(
        request_model,
        request_model.query,
    )

    result.document_ids.append("doc-3")

    assert request_model.document_ids == ["doc-1", "doc-2"]


@pytest.mark.parametrize("top_k", [0, 21])
def test_invalid_text_top_k(executor, request_model, top_k):
    with pytest.raises(ValidationError):
        executor.build_text_request(
            request_model,
            request_model.query,
            top_k=top_k,
        )


@pytest.mark.parametrize("top_k", [0, 21])
def test_invalid_multimodal_top_k(
    executor,
    request_model,
    top_k,
):
    with pytest.raises(ValidationError):
        executor.build_multimodal_request(
            request_model,
            request_model.query,
            top_k=top_k,
        )


def test_multimodal_permission_enforcement(executor):
    request = AgentRequest(
        query="Explain Figure 1.",
        allow_visuals=False,
    )

    with pytest.raises(ValueError, match="disabled"):
        executor.build_multimodal_request(
            request,
            request.query,
        )


def test_text_allowed_when_visuals_disabled(executor):
    request = AgentRequest(
        query="Explain Figure 1.",
        allow_visuals=False,
    )

    result = executor.build_text_request(
        request,
        request.query,
    )

    assert result.query == request.query


def test_injected_text_service(executor):
    assert (
        executor.get_text_service()
        is executor._text_service
    )


def test_injected_multimodal_service(executor):
    assert (
        executor.get_multimodal_service()
        is executor._multimodal_service
    )


def test_lazy_provider_initialization():
    with (
        patch("app.agents.tools.get_rag_service") as text,
        patch(
            "app.agents.tools.get_multimodal_rag_service"
        ) as visual,
    ):
        executor = ResearchToolExecutor()

        text.assert_not_called()
        visual.assert_not_called()

        assert executor.get_text_service() is text.return_value

        text.assert_called_once()
        visual.assert_not_called()


def test_multimodal_provider_selection():
    with (
        patch("app.agents.tools.get_rag_service") as text,
        patch(
            "app.agents.tools.get_multimodal_rag_service"
        ) as visual,
    ):
        executor = ResearchToolExecutor()

        assert (
            executor.get_multimodal_service()
            is visual.return_value
        )

        visual.assert_called_once()
        text.assert_not_called()


def test_disabled_visual_tool_never_calls_service(executor):
    request = AgentRequest(
        query="Explain Figure 1.",
        allow_visuals=False,
    )

    with pytest.raises(ValueError, match="disabled"):
        executor.execute(
            AgentTool.MULTIMODAL_RAG,
            request,
            request.query,
        )

    executor._multimodal_service.ask.assert_not_called()
    executor._text_service.ask.assert_not_called()


def test_unsupported_tool(executor, request_model):
    with pytest.raises(ValueError, match="Unsupported"):
        executor.execute(
            "unknown_tool",
            request_model,
            request_model.query,
        )

    executor._text_service.ask.assert_not_called()
    executor._multimodal_service.ask.assert_not_called()


def test_text_exception_propagates(executor, request_model):
    executor._text_service.ask.side_effect = RuntimeError(
        "Service unavailable"
    )

    with pytest.raises(RuntimeError, match="unavailable"):
        executor.execute(
            AgentTool.TEXT_RAG,
            request_model,
            request_model.query,
        )

    executor._text_service.ask.assert_called_once()
    executor._multimodal_service.ask.assert_not_called()


def test_multimodal_exception_propagates(
    executor,
    request_model,
):
    executor._multimodal_service.ask.side_effect = RuntimeError(
        "Service unavailable"
    )

    with pytest.raises(RuntimeError, match="unavailable"):
        executor.execute(
            AgentTool.MULTIMODAL_RAG,
            request_model,
            request_model.query,
        )

    executor._multimodal_service.ask.assert_called_once()
    executor._text_service.ask.assert_not_called()


@pytest.mark.parametrize(
    "tool",
    [
        AgentTool.TEXT_RAG,
        AgentTool.MULTIMODAL_RAG,
    ],
)
def test_missing_tool_response_rejected(tool):
    with pytest.raises(ValidationError):
        ResearchToolResult(
            tool=tool,
            execution_time_ms=1.0,
        )


@pytest.mark.parametrize(
    "duration",
    [-1, float("nan"), float("inf")],
)
def test_invalid_execution_duration(duration):
    with pytest.raises(ValidationError):
        ResearchToolResult(
            tool=AgentTool.TEXT_RAG,
            execution_time_ms=duration,
        )
