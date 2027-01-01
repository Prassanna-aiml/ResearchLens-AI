from pathlib import Path
from unittest.mock import Mock

import pytest

from app.evaluation.answer_benchmark import (
    DEFAULT_CASE_IDS,
    AnswerBenchmarkRunner,
)
from app.evaluation.dataset_loader import EvaluationDatasetLoader
from app.models.rag import RAGResponse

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
def service(dataset):
    cases = {case.question: case for case in dataset.cases if case.task.value == "text"}

    def ask(request):
        case = cases[request.query]
        evidence = case.evidence[0]

        return RAGResponse.model_validate(
            {
                "question": request.query,
                "answer": case.reference_answer,
                "model": "mock-model",
                "status": "answered",
                "retrieval_strategy": request.retrieval_strategy,
                "sources": [
                    {
                        "source_id": 1,
                        "chunk_id": "chunk-1",
                        "document_id": evidence.document_id,
                        "filename": "paper.pdf",
                        "page_number": evidence.page_number,
                        "text": evidence.reference_text,
                        "score": 0.9,
                        "citation": "paper.pdf",
                    }
                ],
                "retrieved_chunks": 1,
                "used_chunks": 1,
                "retrieval_time_ms": 10.0,
                "generation_time_ms": 20.0,
                "total_time_ms": 30.0,
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 50,
                    "total_tokens": 150,
                },
            }
        )

    mock = Mock()
    mock.ask.side_effect = ask
    return mock


def test_default_benchmark(dataset, service):
    report = AnswerBenchmarkRunner(service).run(dataset)

    assert report["rag_requests"] == 6
    assert len(report["results"]) == 6
    assert service.ask.call_count == 6
    assert report["summary"]["evaluated_questions"] == 6


def test_perfect_reference_answers(dataset, service):
    report = AnswerBenchmarkRunner(service).run(dataset)

    summary = report["summary"]

    assert summary["outcome_accuracy"] == 1.0
    assert summary["mean_exact_match"] == 1.0
    assert summary["mean_token_f1"] == 1.0


def test_token_aggregation(dataset, service):
    report = AnswerBenchmarkRunner(service).run(dataset)

    assert report["summary"]["total_input_tokens"] == 600
    assert report["summary"]["total_output_tokens"] == 300
    assert report["summary"]["total_tokens"] == 900


def test_manual_review_pending(dataset, service):
    report = AnswerBenchmarkRunner(service).run(dataset)

    assert report["summary"]["manual_reviews_pending"] == 6

    for result in report["results"]:
        assert result["manual_review"]["status"] == "pending"
        assert result["manual_review"]["correctness"] is None


def test_selected_cases(dataset, service):
    report = AnswerBenchmarkRunner(service).run(
        dataset,
        case_ids=("TXT-001",),
        max_requests=1,
    )

    assert report["rag_requests"] == 1
    assert report["results"][0]["case_id"] == "TXT-001"


def test_request_configuration(dataset, service):
    AnswerBenchmarkRunner(service).run(
        dataset,
        case_ids=("TXT-001",),
        retrieval_strategy="semantic",
        top_k=3,
    )

    request = service.ask.call_args.args[0]

    assert request.retrieval_strategy == "semantic"
    assert request.top_k == 3


@pytest.mark.parametrize(
    "budget",
    [0, -1, True, 1.5],
)
def test_invalid_budget(dataset, service, budget):
    with pytest.raises(ValueError):
        AnswerBenchmarkRunner(service).run(
            dataset,
            max_requests=budget,
        )

    service.ask.assert_not_called()


def test_budget_exceeded(dataset, service):
    with pytest.raises(ValueError, match="budget exceeded"):
        AnswerBenchmarkRunner(service).run(
            dataset,
            max_requests=5,
        )

    service.ask.assert_not_called()


@pytest.mark.parametrize(
    "case_ids",
    [
        (),
        ("TXT-001", "TXT-001"),
        ("UNKNOWN",),
        ("VIS-001",),
        ("ABS-001",),
    ],
)
def test_invalid_cases(dataset, service, case_ids):
    with pytest.raises(ValueError):
        AnswerBenchmarkRunner(service).run(
            dataset,
            case_ids=case_ids,
        )

    service.ask.assert_not_called()


def test_question_mismatch(dataset, service):
    original = service.ask.side_effect

    def ask(request):
        response = original(request)

        return response.model_copy(update={"question": "Wrong question"})

    service.ask.side_effect = ask

    with pytest.raises(ValueError, match="question mismatch"):
        AnswerBenchmarkRunner(service).run(dataset)


def test_document_scope_violation(dataset, service):
    original = service.ask.side_effect

    def ask(request):
        response = original(request)
        response.sources[0].document_id = "f" * 64
        return response

    service.ask.side_effect = ask

    with pytest.raises(ValueError, match="scope violation"):
        AnswerBenchmarkRunner(service).run(dataset)


def test_generation_failure_propagates(dataset, service):
    service.ask.side_effect = RuntimeError("Generation unavailable")

    with pytest.raises(RuntimeError, match="unavailable"):
        AnswerBenchmarkRunner(service).run(dataset)

    assert service.ask.call_count == 1


def test_default_case_distribution(dataset):
    selected = [case for case in dataset.cases if case.case_id in DEFAULT_CASE_IDS]

    counts = {}

    for case in selected:
        document_id = case.document_ids[0]
        counts[document_id] = counts.get(document_id, 0) + 1

    assert len(counts) == 2
    assert sorted(counts.values()) == [3, 3]
