import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from app.evaluation.dataset_loader import EvaluationDatasetLoader


@dataclass(frozen=True, slots=True)
class ReportSpecification:
    filename: str
    result_key: str | None
    expected_count: int | None


REPORT_SPECIFICATIONS = (
    ReportSpecification("retrieval_benchmark_v1.json", "query_results", 60),
    ReportSpecification("answer_benchmark_v1.json", "results", 6),
    ReportSpecification("citation_benchmark_v1.json", "results", 6),
    ReportSpecification("visual_benchmark_v1.json", "results", 36),
    ReportSpecification("visual_production_benchmark_v1.json", "results", 36),
    ReportSpecification("multimodal_answer_benchmark_v1.json", "results", 4),
    ReportSpecification("agent_routing_benchmark_v1.json", "results", 6),
    ReportSpecification("agent_answer_benchmark_v1.json", "results", 6),
    ReportSpecification("comparison_benchmark_v1.json", "results", 5),
    ReportSpecification("abstention_benchmark_v1.json", "results", 6),
    ReportSpecification("performance_benchmark_v1.json", None, None),
)


class EvaluationReportError(ValueError):
    pass


class EvaluationReportValidator:
    def validate(
        self,
        dataset_path: Path,
        results_dir: Path,
    ) -> dict:
        dataset = EvaluationDatasetLoader().load(dataset_path)
        dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
        known_cases = {case.case_id for case in dataset.cases}

        reports = []

        for specification in REPORT_SPECIFICATIONS:
            path = results_dir / specification.filename

            try:
                report = json.loads(path.read_text())
            except (OSError, ValueError) as exc:
                raise EvaluationReportError(f"Cannot read report: {path.name}") from exc

            if not isinstance(report, dict):
                raise EvaluationReportError(f"Invalid report object: {path.name}")

            version = report.get("dataset_version")
            recorded_hash = report.get("dataset_sha256")

            if version is not None and version != dataset.dataset_version:
                raise EvaluationReportError(f"Dataset version mismatch: {path.name}")

            if recorded_hash is not None and recorded_hash != dataset_hash:
                raise EvaluationReportError(f"Dataset checksum mismatch: {path.name}")

            count = None

            if specification.result_key is not None:
                rows = report.get(specification.result_key)

                if not isinstance(rows, list):
                    raise EvaluationReportError(f"Missing result rows: {path.name}")

                count = len(rows)

                if count != specification.expected_count:
                    raise EvaluationReportError(f"Unexpected result count: {path.name}")

                for row in rows:
                    if not isinstance(row, dict):
                        raise EvaluationReportError(f"Invalid result row: {path.name}")

                    if row.get("case_id") not in known_cases:
                        raise EvaluationReportError(
                            f"Unknown evaluation case: {path.name}"
                        )

            reports.append(
                {
                    "filename": path.name,
                    "valid": True,
                    "result_count": count,
                    "dataset_version_verified": version is not None,
                    "dataset_checksum_verified": recorded_hash is not None,
                }
            )

        return {
            "dataset_name": dataset.dataset_name,
            "dataset_version": dataset.dataset_version,
            "dataset_sha256": dataset_hash,
            "dataset_cases": len(dataset.cases),
            "dataset_papers": len(dataset.papers),
            "validated_reports": len(reports),
            "checksum_verified_reports": sum(
                item["dataset_checksum_verified"] for item in reports
            ),
            "reports": reports,
        }
