from pathlib import Path

import pytest

from app.evaluation.abstention_evaluator import AbstentionEvaluator
from app.evaluation.dataset_loader import EvaluationDatasetLoader
from app.models.rag import RAGResponse, RAGSource


@pytest.fixture(scope="module")
def dataset():
    path = (
        Path(__file__).resolve().parents[2]
        / "evaluation"
        / "datasets"
        / "research_benchmark_v1.json"
    )
    return EvaluationDatasetLoader().load(path)


@pytest.fixture
def abstention_case(dataset):
    return next(case for case in dataset.cases if case.case_id == "ABS-001")


@pytest.fixture
def answerable_case(dataset):
    return next(case for case in dataset.cases if case.case_id == "TXT-001")


def make_response(case, **overrides):
    data = {
        "question": case.question,
        "answer": "Insufficient evidence in the selected papers.",
        "model": "test-model",
        "status": "insufficient_evidence",
        "sources": [],
    }
    data.update(overrides)
    return RAGResponse(**data)


def make_source(case, source_id=1, document_id=None):
    return RAGSource(
        source_id=source_id,
        chunk_id="test-chunk",
        document_id=document_id or case.document_ids[0],
        filename="paper.pdf",
        page_number=1,
        text="Research evidence.",
        score=0.9,
        citation="paper.pdf, page 1",
    )


def test_correct_abstention(abstention_case):
    result = AbstentionEvaluator.evaluate(
        abstention_case,
        make_response(abstention_case),
    )

    assert result.correct_abstention
    assert result.passed
    assert not result.false_answer
    assert result.requires_manual_review


def test_false_answer(abstention_case):
    response = make_response(
        abstention_case,
        status="answered",
        answer="India won the World Cup.",
    )

    result = AbstentionEvaluator.evaluate(abstention_case, response)

    assert result.false_answer
    assert not result.passed


def test_false_abstention(answerable_case):
    result = AbstentionEvaluator.evaluate(
        answerable_case,
        make_response(answerable_case),
    )

    assert result.false_abstention
    assert not result.passed


def test_invalid_citation_status(abstention_case):
    response = make_response(
        abstention_case,
        status="invalid_citations",
    )

    result = AbstentionEvaluator.evaluate(abstention_case, response)

    assert result.invalid_citation_status
    assert not result.correct_abstention
    assert not result.passed


def test_hallucinated_citation(abstention_case):
    response = make_response(
        abstention_case,
        answer="Unsupported information [99].",
    )

    result = AbstentionEvaluator.evaluate(abstention_case, response)

    assert result.hallucinated_citation_ids == (99,)
    assert not result.citation_registry_valid
    assert not result.passed


def test_multiple_hallucinated_citations(abstention_case):
    response = make_response(
        abstention_case,
        answer="Unsupported information [9][12][9].",
    )

    result = AbstentionEvaluator.evaluate(abstention_case, response)

    assert result.hallucinated_citation_ids == (9, 12)


def test_abstention_with_sources(abstention_case):
    response = make_response(
        abstention_case,
        sources=[make_source(abstention_case)],
    )

    result = AbstentionEvaluator.evaluate(abstention_case, response)

    assert result.returned_sources == 1
    assert not result.correct_abstention
    assert not result.passed


def test_abstention_with_valid_citation(abstention_case):
    response = make_response(
        abstention_case,
        answer="Insufficient evidence [1].",
        sources=[make_source(abstention_case)],
    )

    result = AbstentionEvaluator.evaluate(abstention_case, response)

    assert result.citation_registry_valid
    assert not result.hallucinated_citation_ids
    assert not result.passed


@pytest.mark.parametrize("answer", ["", " ", "\n"])
def test_empty_abstention(abstention_case, answer):
    response = make_response(
        abstention_case,
        answer=answer,
    )

    result = AbstentionEvaluator.evaluate(abstention_case, response)

    assert not result.answer_present
    assert not result.passed


def test_document_scope_violation(abstention_case):
    response = make_response(
        abstention_case,
        status="answered",
        answer="Answer [1].",
        sources=[
            make_source(
                abstention_case,
                document_id="unselected-document",
            )
        ],
    )

    result = AbstentionEvaluator.evaluate(abstention_case, response)

    assert not result.document_scope_valid
    assert not result.passed


def test_duplicate_source_ids(answerable_case):
    response = make_response(
        answerable_case,
        status="answered",
        answer="Answer [1].",
        sources=[
            make_source(answerable_case),
            make_source(answerable_case),
        ],
    )

    result = AbstentionEvaluator.evaluate(answerable_case, response)

    assert not result.citation_registry_valid
    assert not result.passed


def test_correct_answer_outcome(answerable_case):
    response = make_response(
        answerable_case,
        status="answered",
        answer="Research answer [1].",
        sources=[make_source(answerable_case)],
    )

    result = AbstentionEvaluator.evaluate(answerable_case, response)

    assert result.passed
    assert not result.false_abstention


def test_answer_without_sources(answerable_case):
    response = make_response(
        answerable_case,
        status="answered",
        answer="Research answer.",
    )

    result = AbstentionEvaluator.evaluate(answerable_case, response)

    assert not result.passed


def test_forbidden_claim_detection(abstention_case):
    case = abstention_case.model_copy(update={"forbidden_claims": ["India won"]})

    response = make_response(
        case,
        answer="India won the tournament.",
    )

    result = AbstentionEvaluator.evaluate(case, response)

    assert result.forbidden_claim_matches == ("India won",)
    assert not result.passed


def test_question_mismatch(abstention_case):
    response = make_response(
        abstention_case,
        question="Different question",
    )

    with pytest.raises(ValueError, match="question"):
        AbstentionEvaluator.evaluate(abstention_case, response)


def test_valid_and_invalid_citation_ids(answerable_case):
    response = make_response(
        answerable_case,
        status="answered",
        answer="Research answer [1][99].",
        sources=[make_source(answerable_case)],
    )

    result = AbstentionEvaluator.evaluate(answerable_case, response)

    assert result.hallucinated_citation_ids == (99,)
    assert not result.passed
