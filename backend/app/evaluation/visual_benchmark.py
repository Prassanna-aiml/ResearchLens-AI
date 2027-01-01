from dataclasses import asdict
from statistics import mean, median
from time import perf_counter

from app.evaluation.dataset_models import EvaluationDataset
from app.evaluation.metric_aggregation import RetrievalMetricAggregator
from app.evaluation.visual_retrieval_evaluator import VisualRetrievalEvaluator
from app.models.visual_retrieval import (
    VisualHybridSearchRequest,
    VisualSearchRequest,
)
from app.multimodal.visual_retrieval_router import VisualRetrievalRouter

STRATEGIES = ("dense", "bm25", "hybrid_rrf")
CUTOFFS = (1, 3, 5)


class VisualBenchmarkRunner:
    def __init__(self, router=None):
        self.router = router if router is not None else VisualRetrievalRouter()

    def search(self, case, strategy):
        request = VisualSearchRequest(
            query=case.question,
            document_ids=case.document_ids,
            top_k=5,
            candidate_top_k=40,
            score_threshold=0.3,
        )

        started = perf_counter()

        if strategy == "dense":
            response = self.router.get_dense_service().search(request)
        elif strategy == "bm25":
            response = self.router.get_sparse_service().search(request)
        elif strategy == "hybrid_rrf":
            response = self.router.get_hybrid_service().search(
                VisualHybridSearchRequest(
                    **request.model_dump(),
                    parent_candidate_top_k=20,
                    rrf_k=60,
                )
            )
        else:
            raise ValueError("Unsupported visual strategy.")

        wall_time_ms = (perf_counter() - started) * 1000

        if response.query != request.query:
            raise ValueError("Visual query mismatch.")

        if response.top_k != request.top_k:
            raise ValueError("Visual top_k mismatch.")

        assets = [hit.asset for hit in response.results]

        if response.total_results != len(assets):
            raise ValueError("Visual result count mismatch.")

        if len(assets) > request.top_k:
            raise ValueError("Visual result limit exceeded.")

        if len({asset.asset_id for asset in assets}) != len(assets):
            raise ValueError("Duplicate visual assets.")

        if any(asset.document_id not in case.document_ids for asset in assets):
            raise ValueError("Visual document scope violation.")

        evaluation = VisualRetrievalEvaluator.evaluate(
            case,
            assets,
            cutoffs=CUTOFFS,
        )

        return {
            "case_id": case.case_id,
            "strategy": strategy,
            "question": case.question,
            "document_ids": case.document_ids,
            "retrieval_method": response.retrieval_method,
            "retrieval_time_ms": response.retrieval_time_ms,
            "wall_time_ms": wall_time_ms,
            "assets": [asset.model_dump(mode="json") for asset in assets],
            "evaluation": evaluation,
        }

    def run(
        self,
        dataset: EvaluationDataset,
        warmup=True,
    ) -> dict:
        cases = [
            case
            for case in dataset.cases
            if case.task.value == "multimodal"
            and case.expected_outcome.value == "answer"
        ]

        if not cases:
            raise ValueError("No multimodal benchmark cases.")

        warmups = []

        if warmup:
            for strategy in STRATEGIES:
                result = self.search(cases[0], strategy)

                warmups.append(
                    {
                        "strategy": strategy,
                        "wall_time_ms": result["wall_time_ms"],
                    }
                )

        results = []
        summaries = {}

        for strategy in STRATEGIES:
            strategy_results = [self.search(case, strategy) for case in cases]

            latencies = [item["wall_time_ms"] for item in strategy_results]

            metrics = {}

            for index, k in enumerate(CUTOFFS):
                aggregated = RetrievalMetricAggregator.aggregate(
                    [item["evaluation"].metrics[index] for item in strategy_results]
                )

                metrics[str(k)] = asdict(aggregated)

            summaries[strategy] = {
                "evaluated_questions": len(strategy_results),
                "metrics": metrics,
                "mean_latency_ms": mean(latencies),
                "median_latency_ms": median(latencies),
                "min_latency_ms": min(latencies),
                "max_latency_ms": max(latencies),
            }

            for item in strategy_results:
                item["evaluation"] = asdict(item["evaluation"])

            results.extend(strategy_results)

        return {
            "dataset_name": dataset.dataset_name,
            "dataset_version": dataset.dataset_version,
            "exact_reference_promotion": False,
            "configuration": {
                "top_k": 5,
                "candidate_top_k": 40,
                "parent_candidate_top_k": 20,
                "rrf_k": 60,
                "score_threshold": 0.3,
                "cutoffs": list(CUTOFFS),
            },
            "measured_searches": len(results),
            "warmup_searches": len(warmups),
            "llm_calls": 0,
            "warmups": warmups,
            "summary": summaries,
            "results": results,
        }
