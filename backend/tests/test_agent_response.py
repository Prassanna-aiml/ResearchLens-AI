import pytest
from pydantic import ValidationError

from app.models.agent_response import AgentResponse


def make_source():
    return {
        "source_id": 1,
        "modality": "text",
        "chunk_id": "chunk-1",
        "document_id": "doc-1",
        "filename": "research.pdf",
        "page_number": 3,
        "text": "Attention combines relevant information.",
        "score": 0.85,
        "citation": "research.pdf, page 3",
    }


def make_payload():
    return {
        "question": "Explain attention.",
        "answer": "Attention combines information [1].",
        "status": "answered",
        "intent": "text_research",
        "tool": "text_rag",
        "routing_reason": "Text research selected.",
        "attempts": 1,
        "max_attempts": 2,
        "evidence_status": "sufficient",
        "sources": [make_source()],
        "cited_source_ids": [1],
        "trace": [
            {
                "sequence": 1,
                "node": "classify",
                "action": "Text research selected.",
                "attempt": 0,
            },
            {
                "sequence": 2,
                "node": "execute_text",
                "action": "Text research executed.",
                "attempt": 1,
            },
            {
                "sequence": 3,
                "node": "assess_evidence",
                "action": "Evidence sufficient.",
                "attempt": 1,
            },
            {
                "sequence": 4,
                "node": "finalize",
                "action": "Research answer accepted.",
                "attempt": 1,
            },
        ],
        "total_time_ms": 100.0,
    }


def test_valid_answered_response():
    response = AgentResponse.model_validate(make_payload())

    assert response.status == "answered"
    assert response.sources[0].modality == "text"
    assert response.cited_source_ids == [1]


@pytest.mark.parametrize(
    ("status", "evidence"),
    [
        ("insufficient_evidence", "insufficient"),
        ("failed", "invalid"),
    ],
)
def test_valid_rejected_response(status, evidence):
    payload = make_payload()

    payload.update(
        status=status,
        evidence_status=evidence,
        answer="Research answer unavailable.",
        sources=[],
        cited_source_ids=[],
    )

    response = AgentResponse.model_validate(payload)

    assert response.status == status
    assert response.sources == []


@pytest.mark.parametrize(
    "status",
    ["pending", "running", "unknown"],
)
def test_nonterminal_status_rejected(status):
    payload = make_payload()
    payload["status"] = status

    with pytest.raises(ValidationError):
        AgentResponse.model_validate(payload)


@pytest.mark.parametrize(
    "field",
    ["question", "answer"],
)
def test_blank_content_rejected(field):
    payload = make_payload()
    payload[field] = "   "

    with pytest.raises(ValidationError):
        AgentResponse.model_validate(payload)


def test_attempt_budget_exceeded():
    payload = make_payload()
    payload["attempts"] = 3
    payload["max_attempts"] = 2

    with pytest.raises(ValidationError):
        AgentResponse.model_validate(payload)


@pytest.mark.parametrize(
    "evidence",
    ["insufficient", "invalid", "not_assessed"],
)
def test_inconsistent_evidence_status(evidence):
    payload = make_payload()
    payload["evidence_status"] = evidence

    with pytest.raises(ValidationError):
        AgentResponse.model_validate(payload)


def test_answer_requires_sources():
    payload = make_payload()
    payload["sources"] = []
    payload["cited_source_ids"] = []

    with pytest.raises(ValidationError):
        AgentResponse.model_validate(payload)


@pytest.mark.parametrize(
    ("status", "evidence"),
    [
        ("failed", "invalid"),
        ("insufficient_evidence", "insufficient"),
    ],
)
def test_rejected_response_cannot_expose_sources(
    status,
    evidence,
):
    payload = make_payload()
    payload["status"] = status
    payload["evidence_status"] = evidence

    with pytest.raises(ValidationError):
        AgentResponse.model_validate(payload)


def test_duplicate_source_ids_rejected():
    payload = make_payload()
    payload["sources"].append(make_source())
    payload["cited_source_ids"] = [1, 1]

    with pytest.raises(ValidationError):
        AgentResponse.model_validate(payload)


def test_citation_mismatch_rejected():
    payload = make_payload()
    payload["cited_source_ids"] = [99]

    with pytest.raises(ValidationError):
        AgentResponse.model_validate(payload)


def test_invalid_source_modality():
    payload = make_payload()
    payload["sources"][0]["modality"] = "unknown"

    with pytest.raises(ValidationError):
        AgentResponse.model_validate(payload)


def test_noncontiguous_trace_rejected():
    payload = make_payload()
    payload["trace"][1]["sequence"] = 8

    with pytest.raises(ValidationError):
        AgentResponse.model_validate(payload)


def test_unordered_trace_attempts_rejected():
    payload = make_payload()
    payload["trace"][1]["attempt"] = 2

    with pytest.raises(ValidationError):
        AgentResponse.model_validate(payload)


def test_trace_attempt_count_mismatch():
    payload = make_payload()
    payload["attempts"] = 2

    with pytest.raises(ValidationError):
        AgentResponse.model_validate(payload)


def test_missing_finalization_rejected():
    payload = make_payload()
    payload["trace"] = payload["trace"][:-1]

    with pytest.raises(ValidationError):
        AgentResponse.model_validate(payload)


def test_empty_trace_rejected():
    payload = make_payload()
    payload["trace"] = []

    with pytest.raises(ValidationError):
        AgentResponse.model_validate(payload)


@pytest.mark.parametrize(
    "latency",
    [-1, float("nan"), float("inf")],
)
def test_invalid_latency_rejected(latency):
    payload = make_payload()
    payload["total_time_ms"] = latency

    with pytest.raises(ValidationError):
        AgentResponse.model_validate(payload)


def test_response_json_roundtrip():
    response = AgentResponse.model_validate(make_payload())

    restored = AgentResponse.model_validate_json(
        response.model_dump_json()
    )

    assert restored == response
