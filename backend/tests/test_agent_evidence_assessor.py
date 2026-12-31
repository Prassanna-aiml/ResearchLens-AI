import pytest

from app.agents.evidence_assessor import ResearchEvidenceAssessor
from app.agents.intent_classifier import ResearchIntentClassifier
from app.agents.state import create_initial_state
from app.models.agent import (
    AgentEvidenceStatus,
    AgentRequest,
)
from app.models.rag import RAGResponse, RAGSource


@pytest.fixture
def assessor():
    return ResearchEvidenceAssessor()


@pytest.fixture
def state():
    request = AgentRequest(
        query="Explain attention.",
        document_ids=["doc-1"],
    )

    state = create_initial_state(request)

    state["routing"] = (
        ResearchIntentClassifier().classify(request)
    )

    state["attempts"] = 1

    return state


def make_source(document_id="doc-1"):
    return RAGSource(
        source_id=1,
        chunk_id="chunk-1",
        document_id=document_id,
        filename="research.pdf",
        page_number=3,
        text="Attention computes weighted representations.",
        score=0.9,
        citation="research.pdf, page 3",
    )


def make_response(
    question="Explain attention.",
    status="answered",
    answer="Attention computes weighted representations [1].",
    sources=None,
):
    if sources is None:
        sources = [make_source()]

    return RAGResponse(
        question=question,
        answer=answer,
        model="test-model",
        status=status,
        retrieval_strategy="reranked",
        sources=sources,
        retrieved_chunks=len(sources),
        used_chunks=len(sources),
    )


def test_sufficient_text_evidence(assessor, state):
    state["text_response"] = make_response()

    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.SUFFICIENT


def test_missing_routing(assessor, state):
    state["routing"] = None

    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.INVALID


def test_missing_response(assessor, state):
    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.INVALID


def test_insufficient_evidence(assessor, state):
    state["text_response"] = make_response(
        status="insufficient_evidence",
        answer="Insufficient evidence.",
        sources=[],
    )

    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.INSUFFICIENT


def test_invalid_citations(assessor, state):
    state["text_response"] = make_response(
        status="invalid_citations",
        answer="Invalid citations.",
        sources=[],
    )

    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.INVALID


def test_wrong_question(assessor, state):
    state["text_response"] = make_response(
        question="Explain convolution."
    )

    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.INVALID


def test_answer_without_sources(assessor, state):
    state["text_response"] = make_response(
        sources=[]
    )

    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.INVALID


def test_blank_answer(assessor, state):
    response = make_response()

    state["text_response"] = response.model_copy(
        update={"answer": "   "}
    )

    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.INVALID


def test_document_scope_violation(assessor, state):
    state["text_response"] = make_response(
        sources=[make_source("other-document")]
    )

    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.INVALID


def test_unrestricted_document_scope(assessor, state):
    state["request"] = state["request"].model_copy(
        update={"document_ids": []}
    )

    state["text_response"] = make_response(
        sources=[make_source("other-document")]
    )

    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.SUFFICIENT


def test_visual_request_without_permission(assessor):
    request = AgentRequest(
        query="Explain Figure 1.",
        document_ids=["doc-1"],
        allow_visuals=False,
    )

    state = create_initial_state(request)

    state["routing"] = (
        ResearchIntentClassifier().classify(request)
    )

    state["text_response"] = make_response(
        question=request.query,
    )

    result = assessor.assess(state)

    assert result.status == AgentEvidenceStatus.INSUFFICIENT


def test_assessment_does_not_mutate_state(
    assessor,
    state,
):
    state["text_response"] = make_response()

    original = state.copy()

    assessor.assess(state)

    assert state == original
    assert (
        state["evidence_status"]
        == AgentEvidenceStatus.NOT_ASSESSED
    )
