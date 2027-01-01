from pathlib import Path
from types import SimpleNamespace

import pytest

from app.evaluation.dataset_loader import EvaluationDatasetLoader
from app.evaluation.multimodal_answer_evaluator import (
    MultimodalAnswerEvaluator,
)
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
def asset(case):
    evidence = case.evidence[0]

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
            "width_pixels": 100,
            "height_pixels": 100,
            "size_bytes": 1024,
            "content_sha256": "b" * 64,
        }
    )


@pytest.fixture
def response(case, asset):
    return SimpleNamespace(
        question=case.question,
        answer="Research answer [1].",
        status="answered",
        generation_performed=True,
        cited_source_ids=[1],
        sources=[
            SimpleNamespace(
                source_id=1,
                modality="visual",
                asset=asset,
            )
        ],
    )


def test_successful_answer(case, response):
    result = MultimodalAnswerEvaluator.evaluate(case, response)

    assert result.passed
    assert result.answered
    assert result.citation_validity
    assert result.document_scope_valid
    assert result.visual_evidence_recovered
    assert result.visual_evidence_recall == 1.0
    assert result.visual_reference_precision == 1.0
    assert result.matching_visual_sources == 1


def test_wrong_question(case, response):
    response.question = "Wrong question"

    with pytest.raises(ValueError, match="Question mismatch"):
        MultimodalAnswerEvaluator.evaluate(case, response)


def test_abstention_case(dataset, response):
    case = next(
        case for case in dataset.cases if case.expected_outcome.value == "abstain"
    )

    with pytest.raises(ValueError, match="answerable"):
        MultimodalAnswerEvaluator.evaluate(case, response)


def test_text_case(dataset, response):
    case = next(case for case in dataset.cases if case.task.value == "text")

    response.question = case.question

    with pytest.raises(ValueError, match="Visual evidence"):
        MultimodalAnswerEvaluator.evaluate(case, response)


@pytest.mark.parametrize(
    "status",
    ["insufficient_evidence", "invalid_citations"],
)
def test_unsuccessful_status(case, response, status):
    response.status = status

    assert not MultimodalAnswerEvaluator.evaluate(case, response).passed


def test_generation_not_performed(case, response):
    response.generation_performed = False

    assert not MultimodalAnswerEvaluator.evaluate(case, response).passed


def test_empty_answer(case, response):
    response.answer = " "

    assert not MultimodalAnswerEvaluator.evaluate(case, response).passed


@pytest.mark.parametrize(
    "cited_ids",
    [[], [99], [1, 1], [0]],
)
def test_invalid_citations(case, response, cited_ids):
    response.cited_source_ids = cited_ids

    result = MultimodalAnswerEvaluator.evaluate(case, response)

    assert not result.citation_validity
    assert not result.passed


def test_duplicate_sources(case, response):
    response.sources *= 2

    result = MultimodalAnswerEvaluator.evaluate(case, response)

    assert not result.citation_validity
    assert not result.passed


def test_wrong_document(case, response):
    response.sources[0].asset = response.sources[0].asset.model_copy(
        update={"document_id": "f" * 64}
    )

    result = MultimodalAnswerEvaluator.evaluate(case, response)

    assert not result.document_scope_valid
    assert not result.passed


def test_wrong_visual_evidence(case, response):
    response.sources[0].asset = response.sources[0].asset.model_copy(
        update={"label": "Figure 999"}
    )

    result = MultimodalAnswerEvaluator.evaluate(case, response)

    assert result.visual_citation_present
    assert not result.visual_evidence_recovered
    assert result.visual_evidence_recall == 0.0
    assert not result.passed


def test_text_only_answer(case, response):
    response.sources = [
        SimpleNamespace(
            source_id=1,
            modality="text",
            document_id=case.document_ids[0],
        )
    ]

    result = MultimodalAnswerEvaluator.evaluate(case, response)

    assert result.citation_validity
    assert not result.visual_citation_present
    assert result.visual_reference_precision == 0.0
    assert not result.passed


def test_mixed_sources(case, response):
    response.sources.append(
        SimpleNamespace(
            source_id=2,
            modality="text",
            document_id=case.document_ids[0],
        )
    )

    response.cited_source_ids.append(2)
    response.answer = "Research answer [1][2]."

    result = MultimodalAnswerEvaluator.evaluate(case, response)

    assert result.passed
    assert result.cited_visual_sources == 1


def test_partial_visual_precision(case, response, asset):
    response.sources.append(
        SimpleNamespace(
            source_id=2,
            modality="visual",
            asset=asset.model_copy(
                update={
                    "asset_id": "c" * 64,
                    "label": "Figure 999",
                }
            ),
        )
    )

    response.cited_source_ids.append(2)
    response.answer = "Research answer [1][2]."

    result = MultimodalAnswerEvaluator.evaluate(case, response)

    assert result.visual_evidence_recall == 1.0
    assert result.visual_reference_precision == 0.5


def test_no_sources(case, response):
    response.sources = []
    response.cited_source_ids = []

    result = MultimodalAnswerEvaluator.evaluate(case, response)

    assert not result.passed
    assert result.cited_visual_sources == 0


@pytest.mark.parametrize(
    "answer",
    [
        "Answer without citations.",
        "Answer with unknown citation [99].",
        "Answer with extra citation [1][99].",
    ],
)
def test_inline_citation_mismatch(case, response, answer):
    response.answer = answer

    result = MultimodalAnswerEvaluator.evaluate(case, response)

    assert not result.citation_validity
    assert not result.passed


def test_repeated_inline_citation(case, response):
    response.answer = "Answer [1]. Additional detail [1]."

    result = MultimodalAnswerEvaluator.evaluate(case, response)

    assert result.citation_validity
    assert result.passed
