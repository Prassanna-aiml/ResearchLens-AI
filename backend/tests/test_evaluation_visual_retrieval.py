from pathlib import Path

import pytest

from app.evaluation.dataset_loader import EvaluationDatasetLoader
from app.evaluation.visual_evidence_matcher import VisualEvidenceMatcher
from app.evaluation.visual_retrieval_evaluator import VisualRetrievalEvaluator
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
def evidence(case):
    return case.evidence[0]


@pytest.fixture
def asset(evidence):
    return VisualAsset.model_validate(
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
            "mime_type": "image/png",
            "width_pixels": 100,
            "height_pixels": 100,
            "size_bytes": 1024,
            "content_sha256": "b" * 64,
        }
    )


def test_exact_match(asset, evidence):
    assert VisualEvidenceMatcher.matches(asset, evidence)


def test_normalized_label(asset, evidence):
    modified = asset.model_copy(update={"label": f"  {asset.label.upper()}  "})

    assert VisualEvidenceMatcher.matches(modified, evidence)


def test_normalized_caption(asset, evidence):
    modified = asset.model_copy(update={"caption": asset.caption.upper()})

    assert VisualEvidenceMatcher.matches(modified, evidence)


@pytest.mark.parametrize(
    "update",
    [
        {"document_id": "f" * 64},
        {"page_number": 999},
        {"label": "Figure 999"},
        {"label": ""},
        {"caption": "Unrelated caption"},
        {"caption": ""},
    ],
)
def test_incorrect_asset(asset, evidence, update):
    modified = asset.model_copy(update=update)

    assert not VisualEvidenceMatcher.matches(modified, evidence)


def test_wrong_visual_type(asset, evidence):
    from app.models.visual import VisualType

    modified = asset.model_copy(update={"visual_type": VisualType.UNKNOWN})

    assert not VisualEvidenceMatcher.matches(modified, evidence)


def test_text_evidence_excluded(asset, dataset):
    evidence = next(
        case.evidence[0] for case in dataset.cases if case.task.value == "text"
    )

    assert not VisualEvidenceMatcher.matches(asset, evidence)


def test_empty_reference(asset, evidence):
    modified = evidence.model_copy(update={"reference_text": " "})

    assert not VisualEvidenceMatcher.matches(asset, modified)


def test_ranked_match(asset, evidence):
    unrelated = asset.model_copy(update={"label": "Figure 999"})

    matches = VisualEvidenceMatcher.match_ranked(
        [unrelated, asset],
        [evidence],
    )

    assert not matches[0].is_relevant
    assert matches[1].is_relevant
    assert matches[1].rank == 2


def test_empty_assets(evidence):
    assert VisualEvidenceMatcher.match_ranked([], [evidence]) == ()


def test_perfect_retrieval(case, asset):
    result = VisualRetrievalEvaluator.evaluate(case, [asset])

    assert result.metrics[0].precision == 1.0
    assert result.metrics[0].recall == 1.0
    assert result.metrics[0].mrr == 1.0


def test_duplicate_assets(case, asset):
    result = VisualRetrievalEvaluator.evaluate(
        case,
        [asset, asset],
        cutoffs=(3,),
    )

    assert result.metrics[0].relevant_retrieved == 1
    assert result.metrics[0].precision == pytest.approx(1 / 3)


def test_no_retrieval(case):
    result = VisualRetrievalEvaluator.evaluate(case, [])

    assert all(metric.recall == 0.0 for metric in result.metrics)


@pytest.mark.parametrize(
    "cutoffs",
    [(), (0,), (-1,), (True,), (1, 1)],
)
def test_invalid_cutoffs(case, cutoffs):
    with pytest.raises(ValueError):
        VisualRetrievalEvaluator.evaluate(case, [], cutoffs=cutoffs)


def test_text_case_rejected(dataset):
    case = next(case for case in dataset.cases if case.task.value == "text")

    with pytest.raises(ValueError, match="visual evidence"):
        VisualRetrievalEvaluator.evaluate(case, [])


def test_abstention_rejected(dataset):
    case = next(
        case for case in dataset.cases if case.expected_outcome.value == "abstain"
    )

    with pytest.raises(ValueError, match="answerable"):
        VisualRetrievalEvaluator.evaluate(case, [])
