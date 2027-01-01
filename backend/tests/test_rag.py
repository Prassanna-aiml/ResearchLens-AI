from unittest.mock import Mock

import pytest

from app.api.routes import rag
from app.main import app
from app.models.rag import LLMResult, RAGRequest, TokenUsage
from app.models.retrieval import RetrievedChunk, SearchResponse
from app.retrieval.context_builder import ContextBuilder
from app.services.rag_service import RAGService
from tests.workspace_client import WorkspaceClient

pytestmark = pytest.mark.usefixtures("signed_in_fixture")


@pytest.fixture
def sample_chunks():
    return [
        RetrievedChunk(
            point_id=f"point-{index}",
            chunk_id=f"chunk-{index}",
            document_id="test-document",
            filename="research.pdf",
            page_number=index + 1,
            chunk_index=index,
            text=f"Attention mechanism evidence {index}.",
            score=0.8 - index * 0.1,
            citation=f"research.pdf, p. {index + 1}",
        )
        for index in range(3)
    ]


@pytest.fixture
def rag_service(sample_chunks):
    search_service = Mock()

    search_service.search.return_value = SearchResponse(
        query="Explain attention.",
        total_results=3,
        top_k=5,
        score_threshold=0.3,
        retrieval_time_ms=100,
        results=sample_chunks,
    )

    llm_service = Mock()

    llm_service.generate.return_value = LLMResult(
        text="Attention processes queries and keys [1].",
        model="test-model",
        generation_time_ms=200,
        usage=TokenUsage(
            input_tokens=100,
            output_tokens=20,
            total_tokens=120,
        ),
    )

    return RAGService(
        search_service=search_service,
        llm_service=llm_service,
    )


def test_context_builder(sample_chunks):
    context, sources = ContextBuilder().build(sample_chunks)

    assert len(sources) == 3
    assert "Attention mechanism evidence" in context


def test_context_source_ids(sample_chunks):
    _, sources = ContextBuilder().build(sample_chunks)

    assert [source.source_id for source in sources] == [1, 2, 3]


def test_context_size_limit(sample_chunks):
    context, sources = ContextBuilder(max_context_chars=1).build(sample_chunks)

    assert context == ""
    assert sources == []


def test_empty_context():
    context, sources = ContextBuilder().build([])

    assert context == ""
    assert sources == []


def test_invalid_context_limit():
    with pytest.raises(ValueError):
        ContextBuilder(max_context_chars=0)


def test_successful_rag_answer(rag_service):
    response = rag_service.ask(RAGRequest(query="Explain attention."))

    assert response.status == "answered"
    assert "[1]" in response.answer
    assert response.used_chunks == 1


def test_citation_extraction():
    citations = RAGService.extract_citation_ids(
        "Evidence [1] and [2]. Another claim [1]."
    )

    assert citations == {1, 2}


def test_invalid_citation(rag_service):
    rag_service.llm_service.generate.return_value.text = "Unsupported claim [99]."

    response = rag_service.ask(RAGRequest(query="Explain attention."))

    assert response.status == "invalid_citations"
    assert response.sources == []


def test_missing_citations(rag_service):
    rag_service.llm_service.generate.return_value.text = "Attention is useful."

    response = rag_service.ask(RAGRequest(query="Explain attention."))

    assert response.status == "invalid_citations"


def test_model_abstention(rag_service):
    rag_service.llm_service.generate.return_value.text = "INSUFFICIENT_EVIDENCE"

    response = rag_service.ask(RAGRequest(query="Unrelated question."))

    assert response.status == "insufficient_evidence"
    assert response.sources == []


def test_no_retrieved_evidence(rag_service):
    search_response = rag_service.search_service.search.return_value

    search_response.results = []
    search_response.total_results = 0

    response = rag_service.ask(RAGRequest(query="Unrelated question."))

    assert response.status == "insufficient_evidence"
    assert response.retrieved_chunks == 0
    assert response.generation_time_ms == 0

    rag_service.llm_service.generate.assert_not_called()


def test_only_cited_sources_returned(rag_service):
    rag_service.llm_service.generate.return_value.text = (
        "Evidence from two passages [1] [3]."
    )

    response = rag_service.ask(RAGRequest(query="Explain attention."))

    assert response.used_chunks == 2

    assert [source.source_id for source in response.sources] == [1, 3]


def test_token_usage_preserved(rag_service):
    response = rag_service.ask(RAGRequest(query="Explain attention."))

    assert response.usage.input_tokens == 100
    assert response.usage.output_tokens == 20
    assert response.usage.total_tokens == 120


def test_rag_endpoint(rag_service):
    app.dependency_overrides[rag.get_rag_service] = (
        lambda: rag_service
    )

    try:
        client = WorkspaceClient(app)

        response = client.post(
            "/api/v1/rag/ask",
            json={"query": "Explain attention."},
        )

        assert response.status_code == 200
        assert response.json()["status"] == "answered"

    finally:
        app.dependency_overrides.pop(
            rag.get_rag_service,
            None,
        )


def test_invalid_rag_request():
    client = WorkspaceClient(app)

    response = client.post(
        "/api/v1/rag/ask",
        json={"query": ""},
    )

    assert response.status_code == 422
