from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean

from app.evaluation.retrieval_metrics import RetrievalMetricResult


@dataclass(frozen=True, slots=True)
class AggregateRetrievalMetrics:
    k: int
    evaluated_queries: int
    precision: float
    recall: float
    hit_rate: float
    mrr: float
    ndcg: float


class RetrievalMetricAggregator:
    @staticmethod
    def aggregate(
        results: Sequence[RetrievalMetricResult],
    ) -> AggregateRetrievalMetrics:
        if not results:
            raise ValueError("At least one result is required.")

        k = results[0].k

        if any(result.k != k for result in results):
            raise ValueError("All results must use the same k.")

        return AggregateRetrievalMetrics(
            k=k,
            evaluated_queries=len(results),
            precision=mean(r.precision for r in results),
            recall=mean(r.recall for r in results),
            hit_rate=mean(r.hit_rate for r in results),
            mrr=mean(r.mrr for r in results),
            ndcg=mean(r.ndcg for r in results),
        )
