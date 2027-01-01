import pytest

from app.comparison.citation_validator import (
    ComparisonCitationErrorCode,
    ComparisonCitationValidator,
)
from app.comparison.context_builder import (
    ComparisonContextResult,
    ContextSourceMapping,
    PaperContextSummary,
)
from app.comparison.evidence_allocator import (
    DimensionEvidenceMatch,
)
from app.comparison.generation_models import (
    GeneratedComparison,
)
from app.models.comparison import (
    ComparabilityStatus,
    ComparisonDimension,
    ComparisonRequest,
    FindingStatus,
)
from app.models.rag import RAGSource

PAPER_A = "a" * 64
PAPER_B = "b" * 64
PAPER_C = "c" * 64

ARCH = ComparisonDimension.ARCHITECTURE
METHOD = ComparisonDimension.METHODOLOGY


@pytest.fixture
def request_data():
    return ComparisonRequest(
        query="Compare the selected research papers.",
        document_ids=[PAPER_A, PAPER_B],
        dimensions=[ARCH],
    )


def make_source(source_id, document_id):
    return RAGSource(
        source_id=source_id,
        chunk_id=f"chunk-{source_id}",
        document_id=document_id,
        filename=f"{document_id[0]}.pdf",
        page_number=1,
        text="Research evidence for the selected paper.",
        score=0.9,
        citation=f"Source {source_id}",
    )


def make_mapping(source_id, document_id, dimension=ARCH):
    return ContextSourceMapping(
        source_id=source_id,
        document_id=document_id,
        matches=[
            DimensionEvidenceMatch(
                dimension=dimension,
                rank=1,
                score=0.9,
            )
        ],
    )


def make_summary(document_id, count=1):
    return PaperContextSummary(
        document_id=document_id,
        allocated_chunks=count,
        context_chunks=count,
        character_budget=1000,
        used_characters=100 if count else 0,
        covered_dimensions=[ARCH] if count else [],
        missing_dimensions=[] if count else [ARCH],
    )


@pytest.fixture
def context():
    return ComparisonContextResult(
        context="{}",
        sources=[
            make_source(1, PAPER_A),
            make_source(2, PAPER_B),
        ],
        source_mappings=[
            make_mapping(1, PAPER_A),
            make_mapping(2, PAPER_B),
        ],
        paper_summaries=[
            make_summary(PAPER_A),
            make_summary(PAPER_B),
        ],
        max_context_chars=24000,
        context_build_time_ms=1.0,
    )


@pytest.fixture
def generated():
    return GeneratedComparison.model_validate(
        {
            "comparisons": [
                {
                    "dimension": "architecture",
                    "findings": [
                        {
                            "document_id": PAPER_A,
                            "status": "supported",
                            "finding": "Architecture of paper A.",
                            "source_ids": [1],
                        },
                        {
                            "document_id": PAPER_B,
                            "status": "supported",
                            "finding": "Architecture of paper B.",
                            "source_ids": [2],
                        },
                    ],
                    "comparability": "comparable",
                    "synthesis": "Architectural comparison.",
                    "source_ids": [1, 2],
                    "limitations": [],
                }
            ],
            "summary": "Comparison of two research papers.",
            "limitations": [],
        }
    )


@pytest.fixture
def validator():
    return ComparisonCitationValidator()


def codes(result):
    return {issue.code for issue in result.issues}


def test_valid_comparison(validator, request_data, context, generated):
    result = validator.validate(request_data, context, generated)

    assert result.is_valid
    assert result.cited_source_ids == (1, 2)
    assert result.issues == ()
    assert result.aligned_citations == 2
    assert result.dimension_mismatches == 0
    assert result.total_finding_citations == 2


def test_unknown_source(validator, request_data, context, generated):
    generated.comparisons[0].findings[0].source_ids = [99]

    result = validator.validate(request_data, context, generated)

    assert not result.is_valid
    assert ComparisonCitationErrorCode.UNKNOWN_SOURCE in codes(result)
    assert result.cited_source_ids == ()


def test_cross_paper_citation(validator, request_data, context, generated):
    generated.comparisons[0].findings[0].source_ids = [2]

    result = validator.validate(request_data, context, generated)

    assert not result.is_valid
    assert ComparisonCitationErrorCode.CROSS_PAPER_CITATION in codes(result)


def test_missing_finding_citations(validator, request_data, context, generated):
    generated.comparisons[0].findings[0].source_ids = []

    result = validator.validate(request_data, context, generated)

    assert ComparisonCitationErrorCode.MISSING_CITATIONS in codes(result)


def test_unsupported_finding_with_citations(
    validator, request_data, context, generated
):
    generated.comparisons[0].findings[0].status = FindingStatus.INSUFFICIENT_EVIDENCE

    result = validator.validate(request_data, context, generated)

    assert ComparisonCitationErrorCode.UNSUPPORTED_CITATIONS in codes(result)


@pytest.mark.parametrize(
    "source_id",
    [True, False, 0, -1, 1.0, "1", None],
)
def test_invalid_finding_source_id(
    validator, request_data, context, generated, source_id
):
    generated.comparisons[0].findings[0].source_ids = [source_id]

    result = validator.validate(request_data, context, generated)

    assert ComparisonCitationErrorCode.INVALID_SOURCE_ID in codes(result)


@pytest.mark.parametrize(
    "source_id",
    [True, False, 0, -1, 1.0, "1", None],
)
def test_invalid_synthesis_source_id(
    validator, request_data, context, generated, source_id
):
    generated.comparisons[0].source_ids = [source_id, 2]

    result = validator.validate(request_data, context, generated)

    assert ComparisonCitationErrorCode.INVALID_SOURCE_ID in codes(result)


def test_duplicate_finding_citations(validator, request_data, context, generated):
    generated.comparisons[0].findings[0].source_ids = [1, 1]

    result = validator.validate(request_data, context, generated)

    assert ComparisonCitationErrorCode.DUPLICATE_CITATIONS in codes(result)


def test_duplicate_synthesis_citations(validator, request_data, context, generated):
    generated.comparisons[0].source_ids = [1, 2, 2]

    result = validator.validate(request_data, context, generated)

    assert ComparisonCitationErrorCode.DUPLICATE_CITATIONS in codes(result)


def test_unknown_synthesis_citation(validator, request_data, context, generated):
    generated.comparisons[0].source_ids = [1, 2, 99]

    result = validator.validate(request_data, context, generated)

    assert ComparisonCitationErrorCode.UNKNOWN_SOURCE in codes(result)


def test_missing_dimension(validator, request_data, context, generated):
    request_data.dimensions = [ARCH, METHOD]

    result = validator.validate(request_data, context, generated)

    assert ComparisonCitationErrorCode.DIMENSION_COVERAGE in codes(result)


def test_unexpected_dimension(validator, request_data, context, generated):
    generated.comparisons[0].dimension = METHOD

    result = validator.validate(request_data, context, generated)

    assert ComparisonCitationErrorCode.DIMENSION_COVERAGE in codes(result)


def test_duplicate_dimensions(validator, request_data, context, generated):
    generated.comparisons.append(generated.comparisons[0].model_copy(deep=True))

    result = validator.validate(request_data, context, generated)

    assert ComparisonCitationErrorCode.DIMENSION_COVERAGE in codes(result)


def test_missing_paper(validator, request_data, context, generated):
    generated.comparisons[0].findings.pop()

    result = validator.validate(request_data, context, generated)

    assert ComparisonCitationErrorCode.PAPER_COVERAGE in codes(result)


def test_reordered_papers(validator, request_data, context, generated):
    generated.comparisons[0].findings.reverse()

    result = validator.validate(request_data, context, generated)

    assert ComparisonCitationErrorCode.PAPER_COVERAGE in codes(result)


def test_unselected_paper(validator, request_data, context, generated):
    generated.comparisons[0].findings[0].document_id = PAPER_C

    result = validator.validate(request_data, context, generated)

    assert ComparisonCitationErrorCode.PAPER_COVERAGE in codes(result)


def test_comparable_synthesis_requires_all_papers(
    validator, request_data, context, generated
):
    generated.comparisons[0].source_ids = [1]

    result = validator.validate(request_data, context, generated)

    assert ComparisonCitationErrorCode.INVALID_SYNTHESIS in codes(result)


def test_valid_partial_comparison(validator, request_data, context, generated):
    comparison = generated.comparisons[0]

    comparison.comparability = ComparabilityStatus.PARTIALLY_COMPARABLE

    comparison.limitations = ["Different experimental configurations."]

    result = validator.validate(request_data, context, generated)

    assert result.is_valid


def test_partial_comparison_requires_two_papers(
    validator, request_data, context, generated
):
    comparison = generated.comparisons[0]

    comparison.comparability = ComparabilityStatus.PARTIALLY_COMPARABLE

    comparison.source_ids = [1]

    result = validator.validate(request_data, context, generated)

    assert ComparisonCitationErrorCode.INVALID_SYNTHESIS in codes(result)


def test_insufficient_evidence_with_synthesis_citations(
    validator, request_data, context, generated
):
    generated.comparisons[0].comparability = ComparabilityStatus.INSUFFICIENT_EVIDENCE

    result = validator.validate(request_data, context, generated)

    assert ComparisonCitationErrorCode.INVALID_SYNTHESIS in codes(result)


def test_valid_abstention(validator, request_data, context, generated):
    comparison = generated.comparisons[0]

    comparison.comparability = ComparabilityStatus.INSUFFICIENT_EVIDENCE

    comparison.source_ids = []
    comparison.limitations = ["Evidence is insufficient."]

    for finding in comparison.findings:
        finding.status = FindingStatus.INSUFFICIENT_EVIDENCE
        finding.source_ids = []
        finding.finding = "Insufficient evidence."

    result = validator.validate(request_data, context, generated)

    assert result.is_valid
    assert result.cited_source_ids == ()
    assert result.total_finding_citations == 0


def test_valid_not_comparable(validator, request_data, context, generated):
    comparison = generated.comparisons[0]

    comparison.comparability = ComparabilityStatus.NOT_COMPARABLE

    comparison.limitations = ["Incompatible experimental metrics."]

    result = validator.validate(request_data, context, generated)

    assert result.is_valid


def test_dimension_mismatch_is_diagnostic(validator, request_data, context, generated):
    request_data.dimensions = [ARCH, METHOD]

    second = generated.comparisons[0].model_copy(deep=True)
    second.dimension = METHOD

    generated.comparisons.append(second)

    result = validator.validate(request_data, context, generated)

    assert result.is_valid
    assert result.aligned_citations == 2
    assert result.dimension_mismatches == 2
    assert result.total_finding_citations == 4


def test_invalid_registry_source_ids(validator, request_data, context, generated):
    context.sources[0].source_id = 5

    result = validator.validate(request_data, context, generated)

    assert codes(result) == {ComparisonCitationErrorCode.INVALID_REGISTRY}
    assert result.cited_source_ids == ()


def test_invalid_registry_mapping_ids(validator, request_data, context, generated):
    context.source_mappings[0].source_id = 99

    result = validator.validate(request_data, context, generated)

    assert codes(result) == {ComparisonCitationErrorCode.INVALID_REGISTRY}


def test_registry_mapping_ownership(validator, request_data, context, generated):
    context.source_mappings[0].document_id = PAPER_B

    result = validator.validate(request_data, context, generated)

    assert codes(result) == {ComparisonCitationErrorCode.INVALID_REGISTRY}


def test_registry_paper_order(validator, request_data, context, generated):
    context.paper_summaries.reverse()

    result = validator.validate(request_data, context, generated)

    assert codes(result) == {ComparisonCitationErrorCode.INVALID_REGISTRY}


def test_registry_source_count(validator, request_data, context, generated):
    context.paper_summaries[0].context_chunks = 0

    result = validator.validate(request_data, context, generated)

    assert codes(result) == {ComparisonCitationErrorCode.INVALID_REGISTRY}


def test_registry_unselected_source(validator, request_data, context, generated):
    context.sources[0].document_id = PAPER_C

    result = validator.validate(request_data, context, generated)

    assert codes(result) == {ComparisonCitationErrorCode.INVALID_REGISTRY}


def test_registry_empty_evidence(validator, request_data, context, generated):
    context.sources[0].text = " "

    result = validator.validate(request_data, context, generated)

    assert codes(result) == {ComparisonCitationErrorCode.INVALID_REGISTRY}


def test_registry_unrequested_dimension(validator, request_data, context, generated):
    context.source_mappings[0].matches[0].dimension = METHOD

    result = validator.validate(request_data, context, generated)

    assert codes(result) == {ComparisonCitationErrorCode.INVALID_REGISTRY}


def test_registry_character_budget(validator, request_data, context, generated):
    context.max_context_chars = 1

    result = validator.validate(request_data, context, generated)

    assert codes(result) == {ComparisonCitationErrorCode.INVALID_REGISTRY}


def test_three_paper_synthesis_must_cite_all_papers(
    validator, request_data, context, generated
):
    request_data.document_ids.append(PAPER_C)

    context.sources.append(make_source(3, PAPER_C))
    context.source_mappings.append(make_mapping(3, PAPER_C))
    context.paper_summaries.append(make_summary(PAPER_C))

    third_finding = (
        generated.comparisons[0]
        .findings[0]
        .model_copy(
            deep=True,
            update={
                "document_id": PAPER_C,
                "source_ids": [3],
            },
        )
    )

    generated.comparisons[0].findings.append(third_finding)

    result = validator.validate(request_data, context, generated)

    assert not result.is_valid
    assert ComparisonCitationErrorCode.INVALID_SYNTHESIS in codes(result)

    generated.comparisons[0].source_ids.append(3)

    result = validator.validate(request_data, context, generated)

    assert result.is_valid
    assert result.cited_source_ids == (1, 2, 3)


def test_deterministic_validation(validator, request_data, context, generated):
    first = validator.validate(request_data, context, generated)

    second = validator.validate(request_data, context, generated)

    assert first == second


def test_validation_does_not_mutate_inputs(validator, request_data, context, generated):
    before = (
        request_data.model_dump(),
        context.model_dump(),
        generated.model_dump(),
    )

    validator.validate(request_data, context, generated)

    after = (
        request_data.model_dump(),
        context.model_dump(),
        generated.model_dump(),
    )

    assert before == after


def test_multiple_errors_are_collected(validator, request_data, context, generated):
    generated.comparisons[0].findings[0].source_ids = [99, 2]

    result = validator.validate(request_data, context, generated)

    assert not result.is_valid

    assert {
        ComparisonCitationErrorCode.UNKNOWN_SOURCE,
        ComparisonCitationErrorCode.CROSS_PAPER_CITATION,
    }.issubset(codes(result))

    assert result.cited_source_ids == ()


def test_registry_mapping_count_mismatch(validator, request_data, context, generated):
    context.source_mappings.pop()

    result = validator.validate(
        request_data,
        context,
        generated,
    )

    assert not result.is_valid

    assert codes(result) == {ComparisonCitationErrorCode.INVALID_REGISTRY}

    assert result.cited_source_ids == ()
    assert result.diagnostics == ()
