from math import log2

import pytest

from app.evaluation.metric_aggregation import RetrievalMetricAggregator
from app.evaluation.retrieval_metrics import RetrievalMetrics


@pytest.mark.parametrize("k", [0, -1, -100, True, False, 1.5, "5", None])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        RetrievalMetrics.evaluate(["a"], {"a": 3}, k)


@pytest.mark.parametrize("grade", [-1, 4, 100, 1.5, True, "3", None])
def test_invalid_grade(grade):
    with pytest.raises(ValueError):
        RetrievalMetrics.evaluate(["a"], {"a": grade}, 1)


@pytest.mark.parametrize("evidence_id", ["", " ", None, 123])
def test_invalid_ground_truth_id(evidence_id):
    with pytest.raises(ValueError):
        RetrievalMetrics.evaluate([], {evidence_id: 3}, 1)


@pytest.mark.parametrize("evidence_id", ["", " ", None, 123])
def test_invalid_retrieved_id(evidence_id):
    with pytest.raises(ValueError):
        RetrievalMetrics.evaluate([evidence_id], {"a": 3}, 1)


@pytest.mark.parametrize("retrieved", ["abc", b"abc"])
def test_invalid_retrieved_sequence(retrieved):
    with pytest.raises(TypeError):
        RetrievalMetrics.evaluate(retrieved, {"a": 3}, 1)


def test_perfect_retrieval():
    result = RetrievalMetrics.evaluate(
        ["a", "b", "c"],
        {"a": 3, "b": 2, "c": 1},
        3,
    )

    assert result.precision == 1.0
    assert result.recall == 1.0
    assert result.hit_rate == 1.0
    assert result.mrr == 1.0
    assert result.ndcg == pytest.approx(1.0)


def test_partial_retrieval():
    result = RetrievalMetrics.evaluate(
        ["x", "a", "y", "b", "z"],
        {"a": 3, "b": 2, "c": 1},
        5,
    )

    assert result.precision == pytest.approx(0.4)
    assert result.recall == pytest.approx(2 / 3)
    assert result.hit_rate == 1.0
    assert result.mrr == 0.5


def test_no_relevant_results():
    result = RetrievalMetrics.evaluate(
        ["x", "y", "z"],
        {"a": 3},
        3,
    )

    assert result.precision == 0.0
    assert result.recall == 0.0
    assert result.hit_rate == 0.0
    assert result.mrr == 0.0
    assert result.ndcg == 0.0


def test_empty_retrieval():
    result = RetrievalMetrics.evaluate([], {"a": 3}, 5)

    assert result.retrieved_count == 0
    assert result.relevant_count == 1
    assert result.relevant_retrieved == 0
    assert result.precision == 0.0
    assert result.recall == 0.0
    assert result.hit_rate == 0.0
    assert result.mrr == 0.0
    assert result.ndcg == 0.0


def test_empty_ground_truth():
    result = RetrievalMetrics.evaluate(["a", "b"], {}, 2)

    assert result.relevant_count == 0
    assert result.recall == 0.0
    assert result.ndcg == 0.0


def test_both_empty():
    result = RetrievalMetrics.evaluate([], {}, 1)

    assert result.precision == 0.0
    assert result.recall == 0.0
    assert result.mrr == 0.0


def test_duplicate_results_do_not_inflate_metrics():
    result = RetrievalMetrics.evaluate(
        ["a", "a", "a"],
        {"a": 3},
        3,
    )

    assert result.relevant_retrieved == 1
    assert result.precision == pytest.approx(1 / 3)
    assert result.recall == 1.0
    assert result.ndcg == pytest.approx(1.0)


def test_duplicates_preserve_original_rank():
    result = RetrievalMetrics.evaluate(
        ["x", "x", "a"],
        {"a": 3},
        3,
    )

    assert result.mrr == pytest.approx(1 / 3)


def test_cutoff_excludes_later_results():
    result = RetrievalMetrics.evaluate(
        ["x", "y", "a"],
        {"a": 3},
        2,
    )

    assert result.relevant_retrieved == 0
    assert result.hit_rate == 0.0


def test_fewer_results_than_k():
    result = RetrievalMetrics.evaluate(
        ["a"],
        {"a": 3},
        5,
    )

    assert result.retrieved_count == 1
    assert result.precision == 0.2
    assert result.recall == 1.0


def test_zero_grade_is_not_relevant():
    result = RetrievalMetrics.evaluate(
        ["a", "b"],
        {"a": 0, "b": 2},
        2,
    )

    assert result.relevant_count == 1
    assert result.relevant_retrieved == 1
    assert result.precision == 0.5
    assert result.mrr == 0.5


def test_all_zero_grades():
    result = RetrievalMetrics.evaluate(
        ["a", "b"],
        {"a": 0, "b": 0},
        2,
    )

    assert result.relevant_count == 0
    assert result.ndcg == 0.0


def test_ndcg_penalizes_poor_ranking():
    relevance = {"a": 3, "b": 2, "c": 1}

    ideal = RetrievalMetrics.evaluate(
        ["a", "b", "c"],
        relevance,
        3,
    )

    reversed_order = RetrievalMetrics.evaluate(
        ["c", "b", "a"],
        relevance,
        3,
    )

    assert ideal.precision == reversed_order.precision
    assert ideal.recall == reversed_order.recall
    assert ideal.ndcg > reversed_order.ndcg


def test_dcg_manual_calculation():
    actual = RetrievalMetrics.discounted_cumulative_gain([3, 2, 1])

    expected = 7 + 3 / log2(3) + 1 / log2(4)

    assert actual == pytest.approx(expected)


def test_ndcg_manual_calculation():
    result = RetrievalMetrics.evaluate(
        ["b", "a"],
        {"a": 3, "b": 2},
        2,
    )

    dcg = 3 + 7 / log2(3)
    idcg = 7 + 3 / log2(3)

    assert result.ndcg == pytest.approx(dcg / idcg)


@pytest.mark.parametrize("k", [1, 2, 3, 5, 10, 20])
def test_metric_bounds(k):
    result = RetrievalMetrics.evaluate(
        ["x", "a", "a", "b", "c"],
        {"a": 3, "b": 2, "c": 1},
        k,
    )

    for metric in (
        result.precision,
        result.recall,
        result.hit_rate,
        result.mrr,
        result.ndcg,
    ):
        assert 0.0 <= metric <= 1.0


def test_aggregate_metrics():
    perfect = RetrievalMetrics.evaluate(
        ["a"],
        {"a": 3},
        1,
    )

    failed = RetrievalMetrics.evaluate(
        ["x"],
        {"a": 3},
        1,
    )

    aggregate = RetrievalMetricAggregator.aggregate([perfect, failed])

    assert aggregate.k == 1
    assert aggregate.evaluated_queries == 2
    assert aggregate.precision == 0.5
    assert aggregate.recall == 0.5
    assert aggregate.hit_rate == 0.5
    assert aggregate.mrr == 0.5
    assert aggregate.ndcg == 0.5


def test_aggregate_single_query():
    result = RetrievalMetrics.evaluate(
        ["a"],
        {"a": 3},
        1,
    )

    aggregate = RetrievalMetricAggregator.aggregate([result])

    assert aggregate.evaluated_queries == 1
    assert aggregate.ndcg == result.ndcg


def test_aggregate_empty_results():
    with pytest.raises(ValueError):
        RetrievalMetricAggregator.aggregate([])


def test_aggregate_mixed_cutoffs():
    first = RetrievalMetrics.evaluate(["a"], {"a": 3}, 1)
    second = RetrievalMetrics.evaluate(["a"], {"a": 3}, 5)

    with pytest.raises(ValueError):
        RetrievalMetricAggregator.aggregate([first, second])
