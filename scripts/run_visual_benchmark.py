import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.evaluation.dataset_loader import EvaluationDatasetLoader
from app.evaluation.visual_benchmark import VisualBenchmarkRunner


def main():
    dataset_path = ROOT / "evaluation" / "datasets" / "research_benchmark_v1.json"

    dataset = EvaluationDatasetLoader().load(dataset_path)

    print(
        "Starting visual retrieval benchmark...",
        flush=True,
    )

    report = VisualBenchmarkRunner().run(dataset)

    report["generated_at"] = datetime.now(UTC).isoformat()

    report["dataset_sha256"] = hashlib.sha256(dataset_path.read_bytes()).hexdigest()

    output = ROOT / "evaluation" / "results" / "visual_benchmark_v1.json"

    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )

    for strategy, summary in report["summary"].items():
        print("\n" + "=" * 80)
        print("STRATEGY:", strategy.upper())
        print("=" * 80)

        for item in report["results"]:
            if item["strategy"] != strategy:
                continue

            matches = item["evaluation"]["matches"]

            relevant_ranks = [
                match["rank"] for match in matches if match["matched_evidence_ids"]
            ]

            print(
                item["case_id"],
                "| Relevant ranks:",
                relevant_ranks,
                "| Assets:",
                len(item["assets"]),
                "| Latency:",
                round(item["wall_time_ms"], 2),
                "ms",
            )

        for k, metrics in summary["metrics"].items():
            print(f"\nK = {k}")

            for key in (
                "precision",
                "recall",
                "hit_rate",
                "mrr",
                "ndcg",
            ):
                print(key, ":", round(metrics[key], 4))

        print(
            "\nMean latency:",
            round(summary["mean_latency_ms"], 2),
            "ms",
        )

        print(
            "Median latency:",
            round(summary["median_latency_ms"], 2),
            "ms",
        )

    print("\nFINAL BENCHMARK SUMMARY")
    print("Measured searches:", report["measured_searches"])
    print("Warm-up searches:", report["warmup_searches"])
    print("LLM calls:", report["llm_calls"])
    print("Report saved:", output)


if __name__ == "__main__":
    main()
