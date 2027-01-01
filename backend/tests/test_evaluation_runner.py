import json
from unittest.mock import Mock

import pytest

from app.evaluation import runner


def test_default_mode():
    args = runner.build_parser().parse_args([])

    assert args.mode == "validate"
    assert args.allow_live is False


@pytest.mark.parametrize(
    "mode",
    ["retrieval", "visual", "answer"],
)
def test_live_execution_requires_permission(mode, monkeypatch):
    execute = Mock()
    monkeypatch.setattr(runner, "execute_benchmark", execute)

    with pytest.raises(SystemExit) as exc:
        runner.main(["--mode", mode])

    assert exc.value.code == 2
    execute.assert_not_called()


def test_invalid_mode():
    with pytest.raises(SystemExit) as exc:
        runner.main(["--mode", "unknown"])

    assert exc.value.code == 2


def test_offline_execution(tmp_path, monkeypatch):
    execute = Mock()
    monkeypatch.setattr(runner, "execute_benchmark", execute)

    assert runner.main(["--output-dir", str(tmp_path)]) == 0

    paths = list(tmp_path.glob("validate_*.json"))

    assert len(paths) == 1

    report = json.loads(paths[0].read_text())

    assert report["validated_reports"] == 11
    assert report["dataset_cases"] == 50
    assert report["execution_mode"] == "validate"
    assert report["additional_llm_calls"] == 0
    assert report["additional_retrieval_calls"] == 0

    execute.assert_not_called()


@pytest.mark.parametrize(
    "mode",
    ["retrieval", "visual", "answer"],
)
def test_authorized_live_execution(mode, tmp_path, monkeypatch):
    execute = Mock(return_value={"benchmark_completed": True})

    monkeypatch.setattr(runner, "execute_benchmark", execute)

    assert (
        runner.main(
            [
                "--mode",
                mode,
                "--allow-live",
                "--output-dir",
                str(tmp_path),
            ]
        )
        == 0
    )

    execute.assert_called_once()

    assert execute.call_args.args[0] == mode

    paths = list(tmp_path.glob(f"{mode}_*.json"))

    assert len(paths) == 1

    report = json.loads(paths[0].read_text())

    assert report["benchmark_completed"] is True
    assert report["execution_mode"] == mode
    assert report["dataset_version"] == "1.0.0"
    assert len(report["dataset_sha256"]) == 64


def test_unique_report_paths(tmp_path):
    first = runner.save_report({"value": 1}, tmp_path, "validate")

    second = runner.save_report({"value": 2}, tmp_path, "validate")

    assert first != second
    assert json.loads(first.read_text())["value"] == 1
    assert json.loads(second.read_text())["value"] == 2


def test_missing_dataset(tmp_path):
    with pytest.raises(SystemExit) as exc:
        runner.main(
            [
                "--dataset",
                str(tmp_path / "missing.json"),
                "--output-dir",
                str(tmp_path),
            ]
        )

    assert exc.value.code == 1


def test_nonfinite_report_rejected(tmp_path):
    with pytest.raises(ValueError):
        runner.save_report(
            {"value": float("nan")},
            tmp_path,
            "validate",
        )

    assert not list(tmp_path.glob("*.json"))
