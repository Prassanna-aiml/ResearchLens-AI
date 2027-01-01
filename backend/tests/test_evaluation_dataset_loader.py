import json

import pytest

from app.evaluation.dataset_loader import (
    EvaluationDatasetError,
    EvaluationDatasetLoader,
)
from app.evaluation.dataset_models import EvaluationDataset


@pytest.fixture
def valid_dataset():
    document_id = "a" * 64

    return {
        "dataset_name": "Loader Test Dataset",
        "dataset_version": "1.0.0",
        "description": "Synthetic loader test.",
        "papers": [
            {
                "document_id": document_id,
                "arxiv_id": "1706.03762v7",
                "title": "Attention Is All You Need",
                "filename": "transformer.pdf",
                "page_count": 15,
            }
        ],
        "cases": [
            {
                "case_id": "ABS-001",
                "task": "abstention",
                "difficulty": "easy",
                "question": "Who won the cricket world cup?",
                "document_ids": [document_id],
                "expected_outcome": "abstain",
            }
        ],
    }


def test_load_valid_dataset(tmp_path, valid_dataset):
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(valid_dataset))

    result = EvaluationDatasetLoader().load(path)

    assert isinstance(result, EvaluationDataset)
    assert len(result.cases) == 1


def test_load_string_path(tmp_path, valid_dataset):
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(valid_dataset))

    result = EvaluationDatasetLoader().load(str(path))

    assert result.dataset_version == "1.0.0"


def test_uppercase_json_extension(tmp_path, valid_dataset):
    path = tmp_path / "dataset.JSON"
    path.write_text(json.dumps(valid_dataset))

    result = EvaluationDatasetLoader().load(path)

    assert len(result.papers) == 1


def test_missing_file(tmp_path):
    with pytest.raises(EvaluationDatasetError, match="does not exist"):
        EvaluationDatasetLoader().load(tmp_path / "missing.json")


def test_directory_rejected(tmp_path):
    with pytest.raises(EvaluationDatasetError, match="does not exist"):
        EvaluationDatasetLoader().load(tmp_path)


@pytest.mark.parametrize("extension", [".txt", ".csv", ".yaml", ""])
def test_invalid_extension(tmp_path, extension):
    path = tmp_path / f"dataset{extension}"
    path.write_text("{}")

    with pytest.raises(EvaluationDatasetError, match="JSON file"):
        EvaluationDatasetLoader().load(path)


@pytest.mark.parametrize(
    "content",
    [
        "",
        "{",
        "not json",
        "{}",
        "[]",
        "null",
        '{"schema_version": 99}',
    ],
)
def test_invalid_dataset_content(tmp_path, content):
    path = tmp_path / "dataset.json"
    path.write_text(content)

    with pytest.raises(
        EvaluationDatasetError,
        match="Unable to load or validate",
    ):
        EvaluationDatasetLoader().load(path)


def test_invalid_utf8(tmp_path):
    path = tmp_path / "dataset.json"
    path.write_bytes(b"\xff\xfe\xff")

    with pytest.raises(EvaluationDatasetError):
        EvaluationDatasetLoader().load(path)


def test_oversized_dataset(tmp_path, monkeypatch):
    path = tmp_path / "dataset.json"
    path.write_bytes(b"x" * 101)

    monkeypatch.setattr(
        EvaluationDatasetLoader,
        "MAX_DATASET_BYTES",
        100,
    )

    with pytest.raises(EvaluationDatasetError, match="exceeds size limit"):
        EvaluationDatasetLoader().load(path)


def test_exact_size_limit(tmp_path, valid_dataset, monkeypatch):
    path = tmp_path / "dataset.json"

    content = json.dumps(valid_dataset).encode()
    path.write_bytes(content)

    monkeypatch.setattr(
        EvaluationDatasetLoader,
        "MAX_DATASET_BYTES",
        len(content),
    )

    result = EvaluationDatasetLoader().load(path)

    assert len(result.cases) == 1


def test_default_size_limit():
    assert EvaluationDatasetLoader.MAX_DATASET_BYTES == 10 * 1024 * 1024
