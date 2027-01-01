import pytest
from pydantic import ValidationError

from app.comparison.evidence_assessment_models import (
    ComparisonEvidenceAssessment,
    DimensionEvidenceAssessment,
    EvidenceGapReason,
    PaperFindingAssessment,
)
from app.models.comparison import (
    ComparabilityStatus,
    ComparisonDimension,
    ComparisonStatus,
    FindingStatus,
)

PAPER_A = "a" * 64
PAPER_B = "b" * 64

DIMENSION = ComparisonDimension.ARCHITECTURE


def supported(document_id=PAPER_A, source_id=1):
    return PaperFindingAssessment(
        document_id=document_id,
        dimension=DIMENSION,
        finding_status=FindingStatus.SUPPORTED,
        paper_context_chunks=3,
        dimension_context_chunks=2,
        cited_source_ids=[source_id],
    )


def unsupported(
    document_id=PAPER_B,
    paper_chunks=0,
    dimension_chunks=0,
    reason=EvidenceGapReason.NO_PAPER_CONTEXT,
):
    return PaperFindingAssessment(
        document_id=document_id,
        dimension=DIMENSION,
        finding_status=FindingStatus.INSUFFICIENT_EVIDENCE,
        paper_context_chunks=paper_chunks,
        dimension_context_chunks=dimension_chunks,
        gap_reason=reason,
    )


def dimension_assessment(
    findings=None,
    comparability=ComparabilityStatus.COMPARABLE,
    limitations=None,
):
    if findings is None:
        findings = [
            supported(),
            supported(PAPER_B, 2),
        ]

    return DimensionEvidenceAssessment(
        dimension=DIMENSION,
        comparability=comparability,
        findings=findings,
        limitations=limitations or [],
    )


def overall(
    assessments=None,
    status=ComparisonStatus.ANSWERED,
    source_ids=None,
):
    if assessments is None:
        assessments = [dimension_assessment()]

    if source_ids is None:
        source_ids = [1, 2]

    return ComparisonEvidenceAssessment(
        status=status,
        document_ids=[PAPER_A, PAPER_B],
        dimensions=[DIMENSION],
        assessments=assessments,
        cited_source_ids=source_ids,
    )


def test_supported_finding():
    result = supported()

    assert result.is_supported
    assert result.has_dimension_context
    assert result.gap_reason == EvidenceGapReason.NONE


def test_supported_cross_dimension_evidence():
    data = supported().model_dump()
    data["dimension_context_chunks"] = 0

    result = PaperFindingAssessment.model_validate(data)

    assert result.is_supported
    assert not result.has_dimension_context


@pytest.mark.parametrize(
    ("paper_chunks", "dimension_chunks", "reason"),
    [
        (0, 0, EvidenceGapReason.NO_PAPER_CONTEXT),
        (3, 0, EvidenceGapReason.NO_DIMENSION_CONTEXT),
        (
            3,
            2,
            EvidenceGapReason.INSUFFICIENT_RELEVANT_EVIDENCE,
        ),
    ],
)
def test_missing_evidence_reasons(
    paper_chunks,
    dimension_chunks,
    reason,
):
    result = unsupported(
        paper_chunks=paper_chunks,
        dimension_chunks=dimension_chunks,
        reason=reason,
    )

    assert not result.is_supported
    assert result.gap_reason == reason
    assert result.cited_source_ids == []


@pytest.mark.parametrize(
    "updates",
    [
        {"dimension_context_chunks": 4},
        {"cited_source_ids": [1, 1]},
        {"cited_source_ids": [1, 2, 3, 4]},
        {"cited_source_ids": []},
        {"cited_source_ids": [True]},
        {"cited_source_ids": [0]},
        {"paper_context_chunks": -1},
        {"gap_reason": EvidenceGapReason.NO_PAPER_CONTEXT},
    ],
)
def test_invalid_supported_assessment(updates):
    data = supported().model_dump()
    data.update(updates)

    with pytest.raises(ValidationError):
        PaperFindingAssessment.model_validate(data)


@pytest.mark.parametrize(
    "updates",
    [
        {"cited_source_ids": [1]},
        {"gap_reason": EvidenceGapReason.NONE},
        {"gap_reason": EvidenceGapReason.NO_DIMENSION_CONTEXT},
    ],
)
def test_invalid_unsupported_assessment(updates):
    data = unsupported().model_dump()
    data.update(updates)

    with pytest.raises(ValidationError):
        PaperFindingAssessment.model_validate(data)


def test_complete_dimension():
    result = dimension_assessment()

    assert result.total_papers == 2
    assert result.supported_papers == 2
    assert result.missing_papers == 0
    assert result.evidence_coverage == 1.0
    assert result.fully_comparable


def test_dimension_with_missing_paper():
    result = dimension_assessment(
        findings=[supported(), unsupported()],
        comparability=ComparabilityStatus.INSUFFICIENT_EVIDENCE,
        limitations=["Second paper lacks relevant evidence."],
    )

    assert result.supported_papers == 1
    assert result.missing_papers == 1
    assert result.evidence_coverage == 0.5
    assert not result.fully_comparable


def test_duplicate_paper_assessments():
    with pytest.raises(ValidationError):
        dimension_assessment(findings=[supported(), supported()])


def test_finding_dimension_mismatch():
    finding = supported(PAPER_B, 2).model_copy(
        update={
            "dimension": ComparisonDimension.METHODOLOGY,
        }
    )

    with pytest.raises(ValidationError):
        dimension_assessment(findings=[supported(), finding])


@pytest.mark.parametrize(
    "comparability",
    [
        ComparabilityStatus.COMPARABLE,
        ComparabilityStatus.PARTIALLY_COMPARABLE,
        ComparabilityStatus.NOT_COMPARABLE,
    ],
)
def test_insufficient_papers_for_comparability(comparability):
    with pytest.raises(ValidationError):
        dimension_assessment(
            findings=[supported(), unsupported()],
            comparability=comparability,
            limitations=["Missing evidence."],
        )


@pytest.mark.parametrize(
    "comparability",
    [
        ComparabilityStatus.PARTIALLY_COMPARABLE,
        ComparabilityStatus.NOT_COMPARABLE,
        ComparabilityStatus.INSUFFICIENT_EVIDENCE,
    ],
)
def test_restricted_comparison_requires_limitation(comparability):
    with pytest.raises(ValidationError):
        dimension_assessment(
            comparability=comparability,
            limitations=["   "],
        )


def test_complete_overall_assessment():
    result = overall()

    assert result.status == ComparisonStatus.ANSWERED
    assert result.expected_findings == 2
    assert result.supported_findings == 2
    assert result.missing_findings == 0
    assert result.unassessed_findings == 0
    assert result.comparable_dimensions == 1
    assert result.evidence_coverage == 1.0


@pytest.mark.parametrize(
    "comparability",
    [
        ComparabilityStatus.PARTIALLY_COMPARABLE,
        ComparabilityStatus.NOT_COMPARABLE,
        ComparabilityStatus.INSUFFICIENT_EVIDENCE,
    ],
)
def test_partial_overall_assessment(comparability):
    result = overall(
        assessments=[
            dimension_assessment(
                comparability=comparability,
                limitations=["Comparison scope is restricted."],
            )
        ],
        status=ComparisonStatus.PARTIAL,
    )

    assert result.supported_findings == 2
    assert result.comparable_dimensions == 0
    assert result.status == ComparisonStatus.PARTIAL


def test_complete_abstention():
    assessment = dimension_assessment(
        findings=[
            unsupported(PAPER_A),
            unsupported(PAPER_B),
        ],
        comparability=ComparabilityStatus.INSUFFICIENT_EVIDENCE,
        limitations=["No supporting evidence."],
    )

    result = overall(
        assessments=[assessment],
        status=ComparisonStatus.INSUFFICIENT_EVIDENCE,
        source_ids=[],
    )

    assert result.supported_findings == 0
    assert result.missing_findings == 2
    assert result.evidence_coverage == 0.0


def test_invalid_citations_discards_assessment():
    result = overall(
        assessments=[],
        status=ComparisonStatus.INVALID_CITATIONS,
        source_ids=[],
    )

    assert result.unassessed_findings == 2
    assert result.missing_findings == 0
    assert result.supported_findings == 0
    assert result.evidence_coverage == 0.0


@pytest.mark.parametrize(
    "updates",
    [
        {"document_ids": [PAPER_A, PAPER_A]},
        {"dimensions": [DIMENSION, DIMENSION]},
        {"cited_source_ids": [1, 1]},
        {"cited_source_ids": [1]},
        {"cited_source_ids": [1, 2, 3]},
        {"assessments": []},
        {"document_ids": [PAPER_B, PAPER_A]},
        {"status": ComparisonStatus.PARTIAL},
        {"status": ComparisonStatus.INSUFFICIENT_EVIDENCE},
        {"status": ComparisonStatus.INVALID_CITATIONS},
        {"dimension_mismatches": -1},
        {"assessment_time_ms": -1},
    ],
)
def test_invalid_overall_assessment(updates):
    data = overall().model_dump()
    data.update(updates)

    with pytest.raises(ValidationError):
        ComparisonEvidenceAssessment.model_validate(data)


def test_partial_status_with_one_supported_finding():
    assessment = dimension_assessment(
        findings=[supported(), unsupported()],
        comparability=ComparabilityStatus.INSUFFICIENT_EVIDENCE,
        limitations=["Only one paper has supporting evidence."],
    )

    result = overall(
        assessments=[assessment],
        status=ComparisonStatus.PARTIAL,
        source_ids=[1],
    )

    assert result.supported_findings == 1
    assert result.missing_findings == 1
    assert result.evidence_coverage == 0.5


def test_assessment_serialization_roundtrip():
    result = overall()

    restored = ComparisonEvidenceAssessment.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result


def test_unknown_field_rejected():
    data = overall().model_dump()
    data["unexpected"] = True

    with pytest.raises(ValidationError):
        ComparisonEvidenceAssessment.model_validate(data)


def test_unsupported_finding_with_available_context_and_citation():
    data = unsupported(
        paper_chunks=3,
        dimension_chunks=2,
        reason=EvidenceGapReason.INSUFFICIENT_RELEVANT_EVIDENCE,
    ).model_dump()

    data["cited_source_ids"] = [1]

    with pytest.raises(
        ValidationError,
        match="Unsupported assessments cannot contain citations",
    ):
        PaperFindingAssessment.model_validate(data)
