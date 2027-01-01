from pathlib import Path
from unittest.mock import Mock

import pytest

from app.evaluation.dataset_loader import EvaluationDatasetLoader
from app.evaluation.retrieval_benchmark import (
    STRATEGIES,
    RetrievalBenchmarkRunner,
)
from app.models.retrieval import RetrievedChunk, SearchResponse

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
def router(dataset):
    cases = {case.question: case for case in dataset.cases if case.task.value == "text"}

    def search(request):
        case = cases[request.query]
        evidence = case.evidence[0]

        chunk = RetrievedChunk(
            point_id="point-1",
            chunk_id="chunk-1",
            document_id=evidence.document_id,
            filename="paper.pdf",
            page_number=evidence.page_number,
            chunk_index=0,
            text=evidence.reference_text,
            score=0.9,
            citation="paper.pdf",
        )

        return SearchResponse(
            query=request.query,
            total_results=1,
            top_k=request.top_k,
            score_threshold=request.score_threshold,
            retrieval_time_ms=10.0,
            results=[chunk],
        )

    mock = Mock()
    mock.search.side_effect = search

    return mock


def test_full_benchmark(dataset, router):
    report = RetrievalBenchmarkRunner(router).run(dataset)

    assert report["total_questions"] == 20
    assert report["total_retrieval_requests"] == 60
    assert report["warmup_requests"] == 3
    assert report["llm_calls"] == 0
    assert len(report["query_results"]) == 60
    assert router.search.call_count == 63


def test_strategy_summaries(dataset, router):
    report = RetrievalBenchmarkRunner(router).run(dataset)

    assert set(report["summaries"]) == set(STRATEGIES)

    for summary in report["summaries"].values():
        assert summary["evaluated_queries"] == 20
        assert set(summary["metrics"]) == {"1", "3", "5", "10"}


def test_perfect_evidence_recovery(dataset, router):
    report = RetrievalBenchmarkRunner(router).run(dataset)

    for summary in report["summaries"].values():
        for k, metrics in summary["metrics"].items():
            assert metrics["recall"] == 1.0
            assert metrics["hit_rate"] == 1.0
            assert metrics["mrr"] == 1.0
            assert metrics["ndcg"] == 1.0
            assert metrics["precision"] == pytest.approx(1 / int(k))


def test_single_strategy(dataset, router):
    report = RetrievalBenchmarkRunner(router).run(
        dataset,
        strategies=("semantic",),
        cutoffs=(1, 5),
        warmup=False,
    )

    assert report["total_retrieval_requests"] == 20
    assert report["warmup_requests"] == 0
    assert router.search.call_count == 20


def test_strategy_order_rotation(dataset, router):
    RetrievalBenchmarkRunner(router).run(
        dataset,
        warmup=False,
    )

    calls = router.search.call_args_list

    strategies = [call.args[0].retrieval_strategy for call in calls[:9]]

    assert strategies == [
        "semantic",
        "hybrid_rrf",
        "reranked",
        "hybrid_rrf",
        "reranked",
        "semantic",
        "reranked",
        "semantic",
        "hybrid_rrf",
    ]


@pytest.mark.parametrize(
    "strategies",
    [
        (),
        ("unknown",),
        ("semantic", "semantic"),
    ],
)
def test_invalid_strategies(dataset, router, strategies):
    with pytest.raises(ValueError):
        RetrievalBenchmarkRunner(router).run(
            dataset,
            strategies=strategies,
        )

    router.search.assert_not_called()


@pytest.mark.parametrize(
    "cutoffs",
    [(), (0,), (-1,), (True,), (1, 1), (21,)],
)
def test_invalid_cutoffs(dataset, router, cutoffs):
    with pytest.raises(ValueError):
        RetrievalBenchmarkRunner(router).run(
            dataset,
            cutoffs=cutoffs,
        )

    router.search.assert_not_called()


@pytest.mark.parametrize(
    "threshold",
    [-1.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_threshold(dataset, router, threshold):
    with pytest.raises(ValueError):
        RetrievalBenchmarkRunner(router).run(
            dataset,
            score_threshold=threshold,
        )

    router.search.assert_not_called()


def test_no_text_cases(dataset, router):
    modified = dataset.model_copy(
        update={"cases": [case for case in dataset.cases if case.task.value != "text"]}
    )

    with pytest.raises(ValueError, match="No answerable"):
        RetrievalBenchmarkRunner(router).run(modified)


def test_document_scope_violation(dataset, router):
    original_search = router.search.side_effect

    def invalid_search(request):
        response = original_search(request)

        response.results[0].document_id = "f" * 64

        return response

    router.search.side_effect = invalid_search

    with pytest.raises(ValueError, match="scope violation"):
        RetrievalBenchmarkRunner(router).run(
            dataset,
            warmup=False,
        )


def test_retrieval_failure_propagates(dataset, router):
    router.search.side_effect = RuntimeError("Retrieval unavailable")

    with pytest.raises(RuntimeError, match="unavailable"):
        RetrievalBenchmarkRunner(router).run(
            dataset,
            warmup=False,
        )
