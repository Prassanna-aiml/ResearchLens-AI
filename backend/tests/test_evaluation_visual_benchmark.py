from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.evaluation.dataset_loader import EvaluationDatasetLoader
from app.evaluation.visual_benchmark import VisualBenchmarkRunner
from app.models.visual import VisualAsset

DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "evaluation"
    / "datasets"
    / "research_benchmark_v1.json"
)


@pytest.fixture(scope="module")
def dataset():
    return EvaluationDatasetLoader().load(DATASET_PATH)


@pytest.fixture
def case(dataset):
    return next(case for case in dataset.cases if case.task.value == "multimodal")


@pytest.fixture
def router(dataset):
    cases = {
        case.question: case for case in dataset.cases if case.task.value == "multimodal"
    }

    def search(request):
        evidence = cases[request.query].evidence[0]

        asset = VisualAsset.model_validate(
            {
                "asset_id": "a" * 64,
                "document_id": evidence.document_id,
                "filename": "paper.pdf",
                "page_number": evidence.page_number,
                "visual_type": evidence.modality.value,
                "label": evidence.visual_label,
                "caption": evidence.reference_text,
                "bbox": {
                    "x0": 0,
                    "y0": 0,
                    "x1": 100,
                    "y1": 100,
                },
                "extraction_method": "embedded_image",
                "relative_path": "test.png",
                "width_pixels": 100,
                "height_pixels": 100,
                "size_bytes": 1024,
                "content_sha256": "b" * 64,
            }
        )

        return SimpleNamespace(
            query=request.query,
            top_k=request.top_k,
            total_results=1,
            retrieval_method="mock",
            retrieval_time_ms=10.0,
            results=[SimpleNamespace(asset=asset)],
        )

    mock = Mock()

    for name in (
        "get_dense_service",
        "get_sparse_service",
        "get_hybrid_service",
    ):
        getattr(mock, name).return_value.search.side_effect = search

    return mock


def test_complete_benchmark(dataset, router):
    report = VisualBenchmarkRunner(router).run(dataset)

    assert report["measured_searches"] == 36
    assert report["warmup_searches"] == 3
    assert report["llm_calls"] == 0
    assert not report["exact_reference_promotion"]


def test_without_warmup(dataset, router):
    report = VisualBenchmarkRunner(router).run(dataset, warmup=False)

    assert report["warmup_searches"] == 0
    assert report["measured_searches"] == 36


def test_perfect_retrieval(dataset, router):
    report = VisualBenchmarkRunner(router).run(dataset)

    for summary in report["summary"].values():
        assert summary["evaluated_questions"] == 12
        assert summary["metrics"]["1"]["hit_rate"] == 1.0
        assert summary["metrics"]["5"]["recall"] == 1.0
        assert summary["metrics"]["5"]["precision"] == 0.2


def test_service_call_counts(dataset, router):
    VisualBenchmarkRunner(router).run(dataset)

    for name in (
        "get_dense_service",
        "get_sparse_service",
        "get_hybrid_service",
    ):
        service = getattr(router, name).return_value
        assert service.search.call_count == 13

    router.search.assert_not_called()


def test_hybrid_configuration(case, router):
    VisualBenchmarkRunner(router).search(case, "hybrid_rrf")

    request = router.get_hybrid_service.return_value.search.call_args.args[0]

    assert request.top_k == 5
    assert request.candidate_top_k == 40
    assert request.parent_candidate_top_k == 20
    assert request.rrf_k == 60


def test_invalid_strategy(case, router):
    with pytest.raises(ValueError, match="Unsupported"):
        VisualBenchmarkRunner(router).search(case, "unknown")


def test_empty_dataset(dataset, router):
    modified = dataset.model_copy(update={"cases": []})

    with pytest.raises(ValueError, match="No multimodal"):
        VisualBenchmarkRunner(router).run(modified)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("query", "Wrong query", "query mismatch"),
        ("top_k", 3, "top_k mismatch"),
        ("total_results", 2, "count mismatch"),
    ],
)
def test_response_mismatch(case, router, field, value, message):
    service = router.get_dense_service.return_value
    original = service.search.side_effect

    def search(request):
        response = original(request)
        setattr(response, field, value)
        return response

    service.search.side_effect = search

    with pytest.raises(ValueError, match=message):
        VisualBenchmarkRunner(router).search(case, "dense")


def test_scope_violation(case, router):
    service = router.get_dense_service.return_value
    original = service.search.side_effect

    def search(request):
        response = original(request)
        response.results[0].asset.document_id = "f" * 64
        return response

    service.search.side_effect = search

    with pytest.raises(ValueError, match="scope violation"):
        VisualBenchmarkRunner(router).search(case, "dense")


def test_duplicate_assets(case, router):
    service = router.get_dense_service.return_value
    original = service.search.side_effect

    def search(request):
        response = original(request)
        response.results *= 2
        response.total_results = 2
        return response

    service.search.side_effect = search

    with pytest.raises(ValueError, match="Duplicate"):
        VisualBenchmarkRunner(router).search(case, "dense")


def test_result_limit(case, router):
    service = router.get_dense_service.return_value
    original = service.search.side_effect

    def search(request):
        response = original(request)
        response.results *= 6
        response.total_results = 6
        return response

    service.search.side_effect = search

    with pytest.raises(ValueError, match="limit exceeded"):
        VisualBenchmarkRunner(router).search(case, "dense")


def test_search_failure(case, router):
    router.get_dense_service.return_value.search.side_effect = RuntimeError(
        "Retrieval unavailable"
    )

    with pytest.raises(RuntimeError, match="unavailable"):
        VisualBenchmarkRunner(router).search(case, "dense")
