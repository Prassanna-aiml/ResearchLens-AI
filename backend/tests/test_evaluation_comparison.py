from pathlib import Path

import pytest

from app.evaluation.comparison_evaluator import ComparisonEvaluator
from app.evaluation.dataset_loader import EvaluationDatasetLoader
from app.models.comparison import (
    ComparisonPaper,
    ComparisonResponse,
    DimensionComparison,
    PaperEvidenceSummary,
    PaperFinding,
)
from app.models.rag import RAGSource


@pytest.fixture
def case():
    dataset = EvaluationDatasetLoader().load(
        Path("../evaluation/datasets/research_benchmark_v1.json")
    )

    return next(item for item in dataset.cases if item.case_id == "CMP-001")


@pytest.fixture
def response(case):
    sources = [
        RAGSource(
            source_id=index,
            chunk_id=f"chunk-{index}",
            document_id=evidence.document_id,
            filename=f"paper-{index}.pdf",
            page_number=evidence.page_number,
            text=evidence.reference_text,
            score=0.95,
            citation=f"Paper {index}",
        )
        for index, evidence in enumerate(case.evidence, start=1)
    ]

    return ComparisonResponse(
        question=case.question,
        status="answered",
        model="test-model",
        retrieval_strategy="reranked",
        papers=[
            ComparisonPaper(
                document_id=document_id,
                filename=f"paper-{index}.pdf",
                indexed_chunks=10,
            )
            for index, document_id in enumerate(case.document_ids, start=1)
        ],
        dimensions=["architecture"],
        comparisons=[
            DimensionComparison(
                dimension="architecture",
                findings=[
                    PaperFinding(
                        document_id=source.document_id,
                        status="supported",
                        finding=source.text,
                        source_ids=[source.source_id],
                    )
                    for source in sources
                ],
                comparability="comparable",
                synthesis=case.reference_answer,
                source_ids=[1, 2],
            )
        ],
        evidence=[
            PaperEvidenceSummary(
                document_id=document_id,
                retrieved_chunks=5,
                context_chunks=3,
                cited_chunks=1,
            )
            for document_id in case.document_ids
        ],
        sources=sources,
        summary=case.reference_answer,
        generation_performed=True,
        retrieval_time_ms=100,
        generation_time_ms=200,
        total_time_ms=350,
    )


def test_complete_comparison(case, response):
    result = ComparisonEvaluator.evaluate(case, response)

    assert result.passed
    assert result.paper_coverage == 1.0
    assert result.dimension_coverage == 1.0
    assert result.supported_finding_coverage == 1.0
    assert result.evidence_recall == 1.0
    assert result.citation_ownership_valid
    assert result.citation_registry_valid


def test_question_mismatch(case, response):
    response.question = "Different question"

    result = ComparisonEvaluator.evaluate(case, response)

    assert not result.question_valid
    assert not result.passed


def test_wrong_page(case, response):
    response.sources[0].page_number += 1

    result = ComparisonEvaluator.evaluate(case, response)

    assert result.evidence_recall == 0.5
    assert not result.passed


def test_irrelevant_evidence(case, response):
    response.sources[0].text = "Unrelated passage"

    result = ComparisonEvaluator.evaluate(case, response)

    assert result.evidence_recall == 0.5
    assert not result.passed


def test_cross_paper_citation(case, response):
    response.comparisons[0].findings[0].source_ids = [2]

    result = ComparisonEvaluator.evaluate(case, response)

    assert not result.citation_ownership_valid
    assert not result.passed


def test_unknown_citation(case, response):
    response.comparisons[0].findings[0].source_ids = [99]

    result = ComparisonEvaluator.evaluate(case, response)

    assert not result.citation_ownership_valid
    assert not result.citation_registry_valid
    assert not result.passed


def test_missing_dimension(case, response):
    response.comparisons = []

    result = ComparisonEvaluator.evaluate(case, response)

    assert result.dimension_coverage == 0.0
    assert not result.passed


def test_duplicate_source(case, response):
    response.sources.append(response.sources[0])

    result = ComparisonEvaluator.evaluate(case, response)

    assert not result.citation_registry_valid
    assert not result.passed


def test_missing_generation(case, response):
    response.generation_performed = False

    result = ComparisonEvaluator.evaluate(case, response)

    assert not result.passed


def test_timing_metrics(case, response):
    result = ComparisonEvaluator.evaluate(case, response)

    assert result.retrieval_time_ms == 100
    assert result.generation_time_ms == 200
    assert result.total_time_ms == 350


def test_scientific_review_required(case, response):
    result = ComparisonEvaluator.evaluate(case, response)

    assert result.requires_scientific_review


def test_evidence_identifiers(case, response):
    result = ComparisonEvaluator.evaluate(case, response)

    assert result.matched_evidence_ids == (
        "CMP-001-E01",
        "CMP-001-E02",
    )
    assert result.expected_evidence_count == 2


def test_invalid_task(case, response):
    invalid_case = case.model_copy(update={"task": type(case.task)("text")})

    with pytest.raises(ValueError, match="comparison case"):
        ComparisonEvaluator.evaluate(invalid_case, response)


def test_missing_ground_truth(case, response):
    invalid_case = case.model_copy(update={"evidence": []})

    with pytest.raises(ValueError, match="evidence is required"):
        ComparisonEvaluator.evaluate(invalid_case, response)


def test_missing_requested_dimensions(case, response):
    invalid_case = case.model_copy(update={"comparison_dimensions": []})

    with pytest.raises(ValueError, match="dimensions are required"):
        ComparisonEvaluator.evaluate(invalid_case, response)


def test_unsupported_finding_with_citation(case, response):
    finding = response.comparisons[0].findings[0]
    finding.status = type(finding.status)("insufficient_evidence")

    result = ComparisonEvaluator.evaluate(case, response)

    assert not result.citation_ownership_valid
    assert result.supported_finding_coverage == 0.5
    assert not result.passed


def test_partial_comparison_with_limitation(case, response):
    response.status = type(response.status)("partial")

    comparison = response.comparisons[0]
    comparison.comparability = type(comparison.comparability)("partially_comparable")
    comparison.limitations = ["Different experimental settings."]

    result = ComparisonEvaluator.evaluate(case, response)

    assert result.limitations_present
    assert result.passed


def test_restricted_comparison_without_limitation(case, response):
    response.status = type(response.status)("partial")

    comparison = response.comparisons[0]
    comparison.comparability = type(comparison.comparability)("partially_comparable")
    comparison.limitations = []

    result = ComparisonEvaluator.evaluate(case, response)

    assert not result.limitations_present
    assert not result.passed


def test_unselected_paper(case, response):
    response.papers[0].document_id = "c" * 64

    result = ComparisonEvaluator.evaluate(case, response)

    assert not result.document_scope_valid
    assert not result.passed


def test_requested_dimension_mismatch(case, response):
    response.dimensions = [type(response.dimensions[0])("methodology")]

    result = ComparisonEvaluator.evaluate(case, response)

    assert not result.passed


def test_global_limitation(case, response):
    response.limitations = ["Different publication contexts."]

    result = ComparisonEvaluator.evaluate(case, response)

    assert result.limitations_present


def test_unsuccessful_response(case, response):
    response.status = type(response.status)("invalid_citations")

    result = ComparisonEvaluator.evaluate(case, response)

    assert not result.passed
