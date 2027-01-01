from pathlib import Path

import pytest

from app.evaluation.dataset_loader import EvaluationDatasetLoader
from app.evaluation.evidence_matcher import TextEvidenceMatcher
from app.evaluation.retrieval_evaluator import TextRetrievalEvaluator
from app.models.retrieval import RetrievedChunk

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
    return next(c for c in dataset.cases if c.task.value == "text")


@pytest.fixture
def evidence(case):
    return case.evidence[0]


@pytest.fixture
def chunk(evidence):
    return RetrievedChunk(
        point_id="point-1",
        chunk_id="chunk-1",
        document_id=evidence.document_id,
        filename="paper.pdf",
        page_number=evidence.page_number,
        chunk_index=0,
        text=f"Introduction. {evidence.reference_text} Conclusion.",
        score=0.9,
        citation="paper.pdf",
    )


def test_exact_evidence_match(chunk, evidence):
    assert TextEvidenceMatcher.matches(chunk, evidence)


def test_case_insensitive_match(chunk, evidence):
    modified = chunk.model_copy(update={"text": chunk.text.upper()})

    assert TextEvidenceMatcher.matches(modified, evidence)


def test_whitespace_normalization(chunk, evidence):
    modified = chunk.model_copy(update={"text": chunk.text.replace(" ", "\n  ")})

    assert TextEvidenceMatcher.matches(modified, evidence)


def test_unicode_normalization():
    assert TextEvidenceMatcher.normalize("ＡＢＣ") == "abc"


def test_soft_hyphen_normalization():
    assert TextEvidenceMatcher.normalize("trans\u00adformer") == "transformer"


def test_wrong_document(chunk, evidence):
    modified = chunk.model_copy(update={"document_id": "f" * 64})

    assert not TextEvidenceMatcher.matches(modified, evidence)


def test_wrong_page(chunk, evidence):
    modified = chunk.model_copy(update={"page_number": chunk.page_number + 1})

    assert not TextEvidenceMatcher.matches(modified, evidence)


def test_unrelated_text(chunk, evidence):
    modified = chunk.model_copy(update={"text": "Unrelated passage."})

    assert not TextEvidenceMatcher.matches(modified, evidence)


def test_visual_evidence_is_excluded(chunk, dataset):
    visual = next(c.evidence[0] for c in dataset.cases if c.task.value == "multimodal")

    assert not TextEvidenceMatcher.matches(chunk, visual)


def test_empty_reference(chunk, evidence):
    modified = evidence.model_copy(update={"reference_text": " "})

    assert not TextEvidenceMatcher.matches(chunk, modified)


def test_ranked_matching(chunk, evidence):
    unrelated = chunk.model_copy(
        update={
            "chunk_id": "chunk-2",
            "text": "Unrelated passage.",
        }
    )

    matches = TextEvidenceMatcher.match_ranked(
        [unrelated, chunk],
        [evidence],
    )

    assert len(matches) == 2
    assert matches[0].rank == 1
    assert not matches[0].is_relevant
    assert matches[0].relevance_grade == 0

    assert matches[1].rank == 2
    assert matches[1].is_relevant
    assert matches[1].matched_evidence_ids == (evidence.evidence_id,)
    assert matches[1].relevance_grade == evidence.relevance_grade


def test_empty_ranked_results(evidence):
    assert TextEvidenceMatcher.match_ranked([], [evidence]) == []


def test_empty_evidence(chunk):
    matches = TextEvidenceMatcher.match_ranked([chunk], [])

    assert not matches[0].is_relevant


def test_evaluator_perfect_match(case, chunk):
    result = TextRetrievalEvaluator.evaluate(
        case,
        [chunk],
        cutoffs=(1, 5),
    )

    assert result.case_id == case.case_id
    assert result.metrics[0].precision == 1.0
    assert result.metrics[0].recall == 1.0
    assert result.metrics[1].precision == 0.2


def test_evaluator_empty_results(case):
    result = TextRetrievalEvaluator.evaluate(case, [])

    assert all(m.recall == 0.0 for m in result.metrics)


def test_evaluator_duplicate_evidence(case, chunk):
    result = TextRetrievalEvaluator.evaluate(
        case,
        [chunk, chunk, chunk],
        cutoffs=(3,),
    )

    assert result.metrics[0].relevant_retrieved == 1
    assert result.metrics[0].precision == pytest.approx(1 / 3)
    assert result.metrics[0].recall == 1.0


def test_evaluator_abstention_rejected(dataset):
    case = next(c for c in dataset.cases if c.expected_outcome.value == "abstain")

    with pytest.raises(ValueError, match="answerable"):
        TextRetrievalEvaluator.evaluate(case, [])


def test_evaluator_visual_case_rejected(dataset):
    case = next(c for c in dataset.cases if c.task.value == "multimodal")

    with pytest.raises(ValueError, match="Text evidence"):
        TextRetrievalEvaluator.evaluate(case, [])


def test_evaluator_multiple_evidence_rejected(dataset):
    case = next(c for c in dataset.cases if c.task.value == "comparison")

    with pytest.raises(ValueError, match="exactly one"):
        TextRetrievalEvaluator.evaluate(case, [])


@pytest.mark.parametrize(
    "cutoffs",
    [(), (0,), (-1,), (True,), (1, 1)],
)
def test_invalid_cutoffs(case, cutoffs):
    with pytest.raises(ValueError):
        TextRetrievalEvaluator.evaluate(
            case,
            [],
            cutoffs=cutoffs,
        )
