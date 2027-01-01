import json
import shutil
from pathlib import Path

import pytest

from app.evaluation.report_validator import (
    EvaluationReportError,
    EvaluationReportValidator,
)

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "evaluation/datasets/research_benchmark_v1.json"
RESULTS = ROOT / "evaluation/results"


@pytest.fixture
def benchmark_files(tmp_path):
    dataset = tmp_path / DATASET.name
    results = tmp_path / "results"

    shutil.copy2(DATASET, dataset)
    shutil.copytree(RESULTS, results)

    return dataset, results


def validate(files):
    dataset, results = files

    return EvaluationReportValidator().validate(
        dataset_path=dataset,
        results_dir=results,
    )


def modify_report(results, filename, update):
    path = results / filename
    report = json.loads(path.read_text())
    update(report)
    path.write_text(json.dumps(report))


def test_valid_reports(benchmark_files):
    report = validate(benchmark_files)

    assert report["validated_reports"] == 11
    assert report["dataset_cases"] == 50
    assert report["dataset_papers"] == 2
    assert report["checksum_verified_reports"] == 5


def test_missing_report(benchmark_files):
    _, results = benchmark_files
    (results / "answer_benchmark_v1.json").unlink()

    with pytest.raises(EvaluationReportError):
        validate(benchmark_files)


def test_invalid_json(benchmark_files):
    _, results = benchmark_files

    (results / "answer_benchmark_v1.json").write_text("{invalid json")

    with pytest.raises(EvaluationReportError):
        validate(benchmark_files)


def test_dataset_version_mismatch(benchmark_files):
    _, results = benchmark_files

    modify_report(
        results,
        "answer_benchmark_v1.json",
        lambda report: report.update(dataset_version="999.0.0"),
    )

    with pytest.raises(EvaluationReportError):
        validate(benchmark_files)


def test_dataset_checksum_mismatch(benchmark_files):
    _, results = benchmark_files

    modify_report(
        results,
        "visual_benchmark_v1.json",
        lambda report: report.update(dataset_sha256="0" * 64),
    )

    with pytest.raises(EvaluationReportError):
        validate(benchmark_files)


def test_missing_result_rows(benchmark_files):
    _, results = benchmark_files

    modify_report(
        results,
        "answer_benchmark_v1.json",
        lambda report: report.pop("results"),
    )

    with pytest.raises(EvaluationReportError):
        validate(benchmark_files)


def test_incorrect_result_count(benchmark_files):
    _, results = benchmark_files

    modify_report(
        results,
        "answer_benchmark_v1.json",
        lambda report: report["results"].pop(),
    )

    with pytest.raises(EvaluationReportError):
        validate(benchmark_files)


def test_unknown_case_id(benchmark_files):
    _, results = benchmark_files

    modify_report(
        results,
        "answer_benchmark_v1.json",
        lambda report: report["results"][0].update(case_id="UNKNOWN-999"),
    )

    with pytest.raises(EvaluationReportError):
        validate(benchmark_files)


def test_invalid_result_row(benchmark_files):
    _, results = benchmark_files

    def update(report):
        report["results"][0] = "invalid row"

    modify_report(
        results,
        "answer_benchmark_v1.json",
        update,
    )

    with pytest.raises(EvaluationReportError):
        validate(benchmark_files)


def test_validation_does_not_modify_reports(benchmark_files):
    _, results = benchmark_files

    before = {path.name: path.read_bytes() for path in results.glob("*.json")}

    validate(benchmark_files)

    after = {path.name: path.read_bytes() for path in results.glob("*.json")}

    assert before == after
