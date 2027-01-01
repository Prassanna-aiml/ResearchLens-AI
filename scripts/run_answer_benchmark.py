import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.evaluation.answer_benchmark import AnswerBenchmarkRunner
from app.evaluation.dataset_loader import EvaluationDatasetLoader


def main():
    dataset = EvaluationDatasetLoader().load(
        ROOT / "evaluation" / "datasets" / "research_benchmark_v1.json"
    )

    print(
        "Starting six-question answer benchmark...",
        flush=True,
    )

    report = AnswerBenchmarkRunner().run(dataset)

    report["generated_at"] = datetime.now(UTC).isoformat()

    output = ROOT / "evaluation" / "results" / "answer_benchmark_v1.json"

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

    for result in report["results"]:
        evaluation = result["evaluation"]
        response = result["response"]

        print("\n" + "=" * 80)
        print("Case:", result["case_id"])
        print("Question:", result["question"])
        print("Expected:", result["reference_answer"])
        print("Generated:", response["answer"])
        print("Status:", response["status"])
        print("Outcome correct:", evaluation["outcome_correct"])
        print(
            "Token F1:",
            round(evaluation["answer_metrics"]["token_f1"], 4),
        )
        print(
            "Literal claim coverage:",
            evaluation["claim_metrics"]["claim_coverage"],
        )
        print("Sources:", len(response["sources"]))

        for source in response["sources"]:
            print(
                "Source",
                source["source_id"],
                "| Page:",
                source["page_number"],
            )
            print(source["text"])

    print("\nANSWER BENCHMARK SUMMARY")
    print("=" * 80)

    for key, value in report["summary"].items():
        print(
            key,
            ":",
            round(value, 4) if isinstance(value, float) else value,
        )

    print("\nRAG requests:", report["rag_requests"])
    print("Report saved:", output)


if __name__ == "__main__":
    main()
