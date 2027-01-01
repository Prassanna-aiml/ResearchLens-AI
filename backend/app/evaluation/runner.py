import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from app.evaluation.dataset_loader import EvaluationDatasetLoader
from app.evaluation.report_validator import (
    EvaluationReportError,
    EvaluationReportValidator,
)

ROOT = Path(__file__).resolve().parents[3]

MODES = ("validate", "retrieval", "visual", "answer")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ResearchLens AI evaluation runner.")

    parser.add_argument(
        "--mode",
        choices=MODES,
        default="validate",
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "evaluation/datasets/research_benchmark_v1.json",
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "evaluation/results",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "evaluation/runs",
    )

    parser.add_argument(
        "--allow-live",
        action="store_true",
        help="Explicitly permit live retrieval or generation.",
    )

    return parser


def execute_benchmark(mode: str, dataset) -> dict:
    if mode == "retrieval":
        from app.evaluation.retrieval_benchmark import RetrievalBenchmarkRunner

        return RetrievalBenchmarkRunner().run(dataset)

    if mode == "visual":
        from app.evaluation.visual_benchmark import VisualBenchmarkRunner

        return VisualBenchmarkRunner().run(dataset)

    if mode == "answer":
        from app.evaluation.answer_benchmark import AnswerBenchmarkRunner

        return AnswerBenchmarkRunner().run(dataset)

    raise ValueError("Unsupported benchmark mode.")


def save_report(
    report: dict,
    output_dir: Path,
    mode: str,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")

    path = output_dir / f"{mode}_{timestamp}.json"

    content = json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    with path.open("x", encoding="utf-8") as file:
        file.write(content + "\n")

    return path


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.mode != "validate" and not args.allow_live:
        parser.error("Live benchmarks require --allow-live.")

    try:
        if args.mode == "validate":
            report = EvaluationReportValidator().validate(
                dataset_path=args.dataset,
                results_dir=args.results_dir,
            )

            report["additional_llm_calls"] = 0
            report["additional_retrieval_calls"] = 0

        else:
            dataset = EvaluationDatasetLoader().load(args.dataset)

            report = execute_benchmark(args.mode, dataset)

            report["dataset_version"] = dataset.dataset_version
            report["dataset_sha256"] = hashlib.sha256(
                args.dataset.read_bytes()
            ).hexdigest()

        report["execution_mode"] = args.mode
        report["generated_at"] = datetime.now(UTC).isoformat()

        path = save_report(
            report,
            args.output_dir,
            args.mode,
        )

    except (EvaluationReportError, OSError, ValueError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")

    print("Evaluation mode:", args.mode)
    print("Evaluation completed.")
    print("Report saved:", path)

    if args.mode == "validate":
        print("Validated reports:", report["validated_reports"])
        print("Dataset cases:", report["dataset_cases"])
        print("Additional API calls: 0")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
