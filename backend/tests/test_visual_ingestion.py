import pytest
from pydantic import ValidationError

from app.models.visual_ingestion import VisualIngestionResult


def successful_result():
    return {
        "status": "indexed",
        "total_assets": 9,
        "total_figures": 5,
        "total_tables": 4,
        "total_image_bytes": 767517,
        "total_representations": 15,
        "total_embeddings": 15,
        "total_indexed": 15,
        "collection_name": "test_visuals",
        "embedding_dimension": 384,
    }


def test_default_result():
    result = VisualIngestionResult()

    assert result.status == "not_requested"
    assert result.total_assets == 0


def test_successful_indexing():
    result = VisualIngestionResult(
        **successful_result()
    )

    assert result.status == "indexed"
    assert result.total_indexed == 15


def test_empty_successful_indexing():
    result = VisualIngestionResult(
        status="no_visuals",
        collection_name="test_visuals",
        embedding_dimension=384,
    )

    assert result.total_assets == 0
    assert result.total_indexed == 0


@pytest.mark.parametrize(
    "stage",
    [
        "extraction",
        "representation",
        "embedding",
        "indexing",
    ],
)
def test_failure_stages(stage):
    result = VisualIngestionResult(
        status="failed",
        failed_stage=stage,
        error_message="Processing failed.",
    )

    assert result.failed_stage == stage


@pytest.mark.parametrize(
    "changes",
    [
        {"total_figures": 4},
        {"total_tables": 3},
        {"total_representations": 14},
        {"total_embeddings": 16},
        {"total_indexed": 16},
        {"total_indexed": 14},
        {"collection_name": ""},
        {"embedding_dimension": 0},
        {"total_assets": -1},
        {"total_image_bytes": -1},
        {"total_time_ms": float("inf")},
        {"total_time_ms": float("nan")},
        {"extraction_time_ms": -1},
        {"failed_stage": "indexing"},
        {"error_message": "Unexpected error"},
        {"status": "no_visuals"},
        {"status": "not_requested"},
    ],
)
def test_invalid_successful_results(changes):
    payload = successful_result()
    payload.update(changes)

    with pytest.raises(ValidationError):
        VisualIngestionResult(**payload)


@pytest.mark.parametrize(
    "payload",
    [
        {"status": "failed"},
        {
            "status": "failed",
            "failed_stage": "indexing",
        },
        {
            "status": "failed",
            "error_message": "Processing failed.",
        },
    ],
)
def test_failure_requires_details(payload):
    with pytest.raises(ValidationError):
        VisualIngestionResult(**payload)


def test_partial_indexing_failure():
    payload = successful_result()

    payload.update(
        status="failed",
        total_indexed=0,
        failed_stage="indexing",
        error_message="Processing failed.",
    )

    result = VisualIngestionResult(**payload)

    assert result.total_assets == 9
    assert result.total_embeddings == 15
    assert result.total_indexed == 0


def test_other_visual_classification():
    result = VisualIngestionResult(
        status="indexed",
        total_assets=1,
        total_other_visuals=1,
        total_representations=1,
        total_embeddings=1,
        total_indexed=1,
        collection_name="test_visuals",
        embedding_dimension=384,
    )

    assert result.total_other_visuals == 1


def test_json_round_trip():
    result = VisualIngestionResult(
        **successful_result()
    )

    restored = VisualIngestionResult.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result
