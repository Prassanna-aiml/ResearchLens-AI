import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.evaluation.dataset_loader import EvaluationDatasetLoader
from app.evaluation.retrieval_benchmark import RetrievalBenchmarkRunner


def main():
    dataset = EvaluationDatasetLoader().load(
        ROOT / "evaluation" / "datasets" / "research_benchmark_v1.json"
    )

    print("Starting retrieval benchmark...", flush=True)

    report = RetrievalBenchmarkRunner().run(dataset)

    report["generated_at"] = datetime.now(UTC).isoformat()

    output = ROOT / "evaluation" / "results" / "retrieval_benchmark_v1.json"

    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )

    print("\nRETRIEVAL BENCHMARK RESULTS")
    print("=" * 94)

    print(
        f"{'Strategy':<15}"
        f"{'K':>4}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'Hit Rate':>12}"
        f"{'MRR':>12}"
        f"{'nDCG':>12}"
    )

    for strategy, summary in report["summaries"].items():
        for k, metrics in summary["metrics"].items():
            print(
                f"{strategy:<15}"
                f"{k:>4}"
                f"{metrics['precision']:>12.4f}"
                f"{metrics['recall']:>12.4f}"
                f"{metrics['hit_rate']:>12.4f}"
                f"{metrics['mrr']:>12.4f}"
                f"{metrics['ndcg']:>12.4f}"
            )

    print("\nLATENCY BENCHMARK")
    print("-" * 65)

    for strategy, summary in report["summaries"].items():
        print(
            f"{strategy:<15}"
            f"Mean: {summary['mean_latency_ms']:>9.2f} ms"
            f" | Median: {summary['median_latency_ms']:>9.2f} ms"
        )

    print("\nTotal questions:", report["total_questions"])
    print("Measured requests:", report["total_retrieval_requests"])
    print("Warmup requests:", report["warmup_requests"])
    print("LLM calls:", report["llm_calls"])
    print("Total time:", round(report["total_time_ms"] / 1000, 2), "s")
    print("Report saved:", output)


if __name__ == "__main__":
    main()
