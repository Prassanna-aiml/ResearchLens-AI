from pathlib import Path
from types import SimpleNamespace

import pytest

from app.evaluation.agent_evaluator import AgentEvaluator
from app.evaluation.dataset_loader import EvaluationDatasetLoader
from app.models.agent import AgentExecutionStatus, AgentTool

DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "evaluation"
    / "datasets"
    / "research_benchmark_v1.json"
)


@pytest.fixture(scope="module")
def dataset():
    return EvaluationDatasetLoader().load(DATASET_PATH)


@pytest.fixture
def case(dataset):
    return next(case for case in dataset.cases if case.case_id == "AGT-001")


@pytest.fixture
def response(case):
    evidence = case.evidence[0]

    return SimpleNamespace(
        question=case.question,
        answer="Research answer [1].",
        status=AgentExecutionStatus.ANSWERED,
        tool=AgentTool.TEXT_RAG,
        attempts=1,
        max_attempts=2,
        total_time_ms=100.0,
        cited_source_ids=[1],
        sources=[
            SimpleNamespace(
                source_id=1,
                modality="text",
                document_id=evidence.document_id,
                page_number=evidence.page_number,
                text=evidence.reference_text,
            )
        ],
        trace=[
            SimpleNamespace(
                sequence=1,
                attempt=0,
                node="classify",
            ),
            SimpleNamespace(
                sequence=2,
                attempt=1,
                node="execute_text",
            ),
            SimpleNamespace(
                sequence=3,
                attempt=1,
                node="assess_evidence",
            ),
            SimpleNamespace(
                sequence=4,
                attempt=1,
                node="finalize",
            ),
        ],
    )


def test_success(case, response):
    result = AgentEvaluator.evaluate(case, response)

    assert result.passed
    assert result.routing_correct
    assert result.evidence_recall == 1.0
    assert result.retries == 0


def test_wrong_question(case, response):
    response.question = "Wrong question"

    with pytest.raises(ValueError, match="Question mismatch"):
        AgentEvaluator.evaluate(case, response)


def test_missing_expected_tool(case, response):
    case = case.model_copy(update={"expected_tool": None})

    with pytest.raises(ValueError, match="Expected tool"):
        AgentEvaluator.evaluate(case, response)


def test_wrong_tool(case, response):
    response.tool = AgentTool.MULTIMODAL_RAG

    result = AgentEvaluator.evaluate(case, response)

    assert not result.routing_correct
    assert not result.passed


def test_attempt_budget_exceeded(case, response):
    response.attempts = 3

    result = AgentEvaluator.evaluate(case, response)

    assert not result.attempt_budget_valid
    assert not result.passed


def test_successful_retry(case, response):
    response.attempts = 2

    response.trace = [
        *response.trace[:3],
        SimpleNamespace(sequence=4, attempt=1, node="correct_retrieval"),
        SimpleNamespace(sequence=5, attempt=2, node="execute_text"),
        SimpleNamespace(sequence=6, attempt=2, node="assess_evidence"),
        SimpleNamespace(sequence=7, attempt=2, node="finalize"),
    ]

    result = AgentEvaluator.evaluate(case, response)

    assert result.passed
    assert result.retries == 1


@pytest.mark.parametrize(
    "answer",
    [
        "Answer without citations.",
        "Answer [99].",
        "Answer [1][99].",
    ],
)
def test_invalid_inline_citations(case, response, answer):
    response.answer = answer

    result = AgentEvaluator.evaluate(case, response)

    assert not result.citation_validity
    assert not result.passed


def test_wrong_document(case, response):
    response.sources[0].document_id = "f" * 64

    result = AgentEvaluator.evaluate(case, response)

    assert not result.document_scope_valid
    assert not result.passed


def test_wrong_page(case, response):
    response.sources[0].page_number += 1

    result = AgentEvaluator.evaluate(case, response)

    assert result.evidence_recall == 0.0
    assert not result.passed


def test_missing_evidence(case, response):
    response.sources[0].text = "Unrelated passage."

    result = AgentEvaluator.evaluate(case, response)

    assert result.evidence_recall == 0.0
    assert not result.passed


def test_empty_trace(case, response):
    response.trace = []

    result = AgentEvaluator.evaluate(case, response)

    assert not result.trace_valid
    assert not result.passed


def test_invalid_trace_sequence(case, response):
    response.trace[1].sequence = 99

    assert not AgentEvaluator.evaluate(case, response).trace_valid


def test_missing_finalization(case, response):
    response.trace[-1].node = "execute"

    assert not AgentEvaluator.evaluate(case, response).trace_valid


def test_unexpected_abstention(case, response):
    response.status = AgentExecutionStatus.INSUFFICIENT_EVIDENCE
    response.sources = []
    response.cited_source_ids = []
    response.answer = "Insufficient evidence."

    result = AgentEvaluator.evaluate(case, response)

    assert not result.outcome_correct
    assert not result.passed


def test_expected_abstention(case, response):
    case = type(case).model_validate(
        {
            **case.model_dump(),
            "expected_outcome": "abstain",
            "reference_answer": None,
            "evidence": [],
            "expected_claims": [],
        }
    )

    response.status = AgentExecutionStatus.INSUFFICIENT_EVIDENCE
    response.sources = []
    response.cited_source_ids = []
    response.answer = "Insufficient evidence."

    result = AgentEvaluator.evaluate(case, response)

    assert result.outcome_correct
    assert result.citation_validity
    assert result.passed
