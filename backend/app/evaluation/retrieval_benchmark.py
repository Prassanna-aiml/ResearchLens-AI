from dataclasses import asdict, dataclass
from statistics import mean, median
from time import perf_counter

from app.evaluation.dataset_models import EvaluationDataset
from app.evaluation.metric_aggregation import (
    RetrievalMetricAggregator,
)
from app.evaluation.retrieval_evaluator import (
    TextRetrievalEvaluation,
    TextRetrievalEvaluator,
)
from app.evaluation.retrieval_metrics import RetrievalMetrics
from app.models.rag import RAGRequest
from app.retrieval.retrieval_router import RetrievalRouter

STRATEGIES = (
    "semantic",
    "hybrid_rrf",
    "reranked",
)

DEFAULT_CUTOFFS = (1, 3, 5, 10)


@dataclass(frozen=True, slots=True)
class BenchmarkQueryResult:
    case_id: str
    question: str
    document_ids: tuple[str, ...]
    strategy: str
    retrieval_time_ms: float
    wall_time_ms: float
    evaluation: TextRetrievalEvaluation


class RetrievalBenchmarkRunner:
    def __init__(self, retrieval_router=None):
        self.router = (
            retrieval_router if retrieval_router is not None else RetrievalRouter()
        )

    def run(
        self,
        dataset: EvaluationDataset,
        strategies=STRATEGIES,
        cutoffs=DEFAULT_CUTOFFS,
        score_threshold=0.3,
        warmup=True,
    ) -> dict:
        strategies = tuple(strategies)
        cutoffs = tuple(cutoffs)

        if not strategies:
            raise ValueError("At least one strategy is required.")

        if len(strategies) != len(set(strategies)):
            raise ValueError("Duplicate strategies are not allowed.")

        if any(s not in STRATEGIES for s in strategies):
            raise ValueError("Unsupported retrieval strategy.")

        if not cutoffs:
            raise ValueError("At least one cutoff is required.")

        for k in cutoffs:
            RetrievalMetrics.validate_k(k)

        if len(cutoffs) != len(set(cutoffs)):
            raise ValueError("Duplicate cutoffs are not allowed.")

        if max(cutoffs) > 20:
            raise ValueError("Maximum supported cutoff is 20.")

        if not -1.0 <= score_threshold <= 1.0:
            raise ValueError("Invalid score threshold.")

        cases = [
            case
            for case in dataset.cases
            if case.task.value == "text" and case.expected_outcome.value == "answer"
        ]

        if not cases:
            raise ValueError("No answerable text cases found.")

        top_k = max(cutoffs)

        if warmup:
            case = cases[0]

            for strategy in strategies:
                self.router.search(
                    RAGRequest(
                        query=case.question,
                        document_ids=case.document_ids,
                        retrieval_strategy=strategy,
                        top_k=top_k,
                        score_threshold=score_threshold,
                    )
                )

        results = []
        started = perf_counter()

        for index, case in enumerate(cases):
            shift = index % len(strategies)

            ordered = strategies[shift:] + strategies[:shift]

            for strategy in ordered:
                request = RAGRequest(
                    query=case.question,
                    document_ids=case.document_ids,
                    retrieval_strategy=strategy,
                    top_k=top_k,
                    score_threshold=score_threshold,
                )

                query_started = perf_counter()
                response = self.router.search(request)
                wall_time = (perf_counter() - query_started) * 1000

                if any(
                    chunk.document_id not in case.document_ids
                    for chunk in response.results
                ):
                    raise ValueError(f"Document scope violation: {case.case_id}")

                evaluation = TextRetrievalEvaluator.evaluate(
                    case,
                    response.results,
                    cutoffs=cutoffs,
                )

                results.append(
                    BenchmarkQueryResult(
                        case_id=case.case_id,
                        question=case.question,
                        document_ids=tuple(case.document_ids),
                        strategy=strategy,
                        retrieval_time_ms=response.retrieval_time_ms,
                        wall_time_ms=wall_time,
                        evaluation=evaluation,
                    )
                )

        summaries = {}

        for strategy in strategies:
            selected = [result for result in results if result.strategy == strategy]

            metrics = {}

            for k in cutoffs:
                values = [
                    metric
                    for result in selected
                    for metric in result.evaluation.metrics
                    if metric.k == k
                ]

                metrics[str(k)] = asdict(RetrievalMetricAggregator.aggregate(values))

            times = [result.wall_time_ms for result in selected]

            summaries[strategy] = {
                "evaluated_queries": len(selected),
                "mean_latency_ms": mean(times),
                "median_latency_ms": median(times),
                "min_latency_ms": min(times),
                "max_latency_ms": max(times),
                "metrics": metrics,
            }

        return {
            "dataset_name": dataset.dataset_name,
            "dataset_version": dataset.dataset_version,
            "total_questions": len(cases),
            "total_retrieval_requests": len(results),
            "warmup_requests": len(strategies) if warmup else 0,
            "strategies": list(strategies),
            "cutoffs": list(cutoffs),
            "score_threshold": score_threshold,
            "llm_calls": 0,
            "total_time_ms": (perf_counter() - started) * 1000,
            "summaries": summaries,
            "query_results": [asdict(result) for result in results],
        }
