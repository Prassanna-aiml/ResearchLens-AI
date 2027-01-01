from pathlib import Path

import pytest

from app.evaluation.citation_metrics import CitationMetrics
from app.evaluation.dataset_loader import EvaluationDatasetLoader
from app.models.rag import RAGSource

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
def evidence(dataset):
    return next(case.evidence[0] for case in dataset.cases if case.task.value == "text")


@pytest.fixture
def source(evidence):
    return RAGSource(
        source_id=1,
        chunk_id="chunk-1",
        document_id=evidence.document_id,
        filename="paper.pdf",
        page_number=evidence.page_number,
        text=evidence.reference_text,
        score=0.9,
        citation="paper.pdf",
    )


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Answer [1]", (1,)),
        ("Answer [1][2]", (1, 2)),
        ("Answer [3][1][3]", (3, 1)),
        ("No citations", ()),
        ("[0][-1][01]", ()),
        ("[abc][1.5]", ()),
        ("[10][20]", (10, 20)),
        ("[1234567890]", ()),
    ],
)
def test_extract_ids(answer, expected):
    assert CitationMetrics.extract_ids(answer) == expected


def test_perfect_citation(source, evidence):
    result = CitationMetrics.evaluate(
        "Answer [1]",
        [source],
        [evidence],
    )

    assert result.citation_validity == 1.0
    assert result.reference_match_precision == 1.0
    assert result.evidence_recall == 1.0
    assert result.requires_entailment_review


def test_unknown_citation(source, evidence):
    result = CitationMetrics.evaluate(
        "Answer [1][9]",
        [source],
        [evidence],
    )

    assert result.valid_ids == (1,)
    assert result.invalid_ids == (9,)
    assert result.citation_validity == 0.5
    assert result.reference_match_precision == 0.5


def test_duplicate_citation(source, evidence):
    result = CitationMetrics.evaluate(
        "Answer [1][1][1]",
        [source],
        [evidence],
    )

    assert result.total_citations == 1


def test_uncited_source(source, evidence):
    second = source.model_copy(update={"source_id": 2})

    result = CitationMetrics.evaluate(
        "Answer [1]",
        [source, second],
        [evidence],
    )

    assert result.uncited_source_ids == (2,)


def test_no_citations(source, evidence):
    result = CitationMetrics.evaluate(
        "Answer",
        [source],
        [evidence],
    )

    assert result.citation_validity == 0.0
    assert result.reference_match_precision == 0.0
    assert result.evidence_recall == 0.0


def test_no_sources(evidence):
    result = CitationMetrics.evaluate(
        "Answer [1]",
        [],
        [evidence],
    )

    assert result.invalid_ids == (1,)
    assert result.citation_validity == 0.0


def test_no_evidence(source):
    result = CitationMetrics.evaluate(
        "Answer [1]",
        [source],
        [],
    )

    assert result.citation_validity == 1.0
    assert result.evidence_recall == 0.0


def test_wrong_document(source, evidence):
    modified = source.model_copy(update={"document_id": "f" * 64})

    assert not CitationMetrics.matches_evidence(modified, evidence)


def test_wrong_page(source, evidence):
    modified = source.model_copy(update={"page_number": source.page_number + 1})

    assert not CitationMetrics.matches_evidence(modified, evidence)


def test_unrelated_passage(source, evidence):
    modified = source.model_copy(update={"text": "Unrelated evidence."})

    result = CitationMetrics.evaluate(
        "Answer [1]",
        [modified],
        [evidence],
    )

    assert result.citation_validity == 1.0
    assert result.reference_match_precision == 0.0
    assert result.evidence_recall == 0.0


def test_visual_evidence_excluded(source, dataset):
    visual = next(
        case.evidence[0] for case in dataset.cases if case.task.value == "multimodal"
    )

    assert not CitationMetrics.matches_evidence(source, visual)


def test_empty_reference(source, evidence):
    modified = evidence.model_copy(update={"reference_text": " "})

    assert not CitationMetrics.matches_evidence(source, modified)


def test_duplicate_sources(source, evidence):
    with pytest.raises(ValueError, match="Duplicate source"):
        CitationMetrics.evaluate(
            "Answer [1]",
            [source, source],
            [evidence],
        )


def test_duplicate_evidence(source, evidence):
    with pytest.raises(ValueError, match="Duplicate evidence"):
        CitationMetrics.evaluate(
            "Answer [1]",
            [source],
            [evidence, evidence],
        )


def test_multiple_matching_sources(source, evidence):
    second = source.model_copy(update={"source_id": 2})

    result = CitationMetrics.evaluate(
        "Answer [1][2]",
        [source, second],
        [evidence],
    )

    assert result.matching_source_ids == (1, 2)
    assert result.evidence_recall == 1.0
    assert result.matched_evidence_ids == (evidence.evidence_id,)
