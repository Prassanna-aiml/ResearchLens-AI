import pytest

from app.comparison.context_builder import (
    ComparisonContextResult,
    ContextSourceMapping,
    PaperContextSummary,
)
from app.comparison.evidence_allocator import (
    DimensionEvidenceMatch,
)
from app.comparison.evidence_assessment_models import (
    EvidenceGapReason,
)
from app.comparison.evidence_assessor import (
    ComparisonEvidenceAssessor,
    ComparisonEvidenceError,
)
from app.comparison.generation_models import (
    GeneratedComparison,
)
from app.models.comparison import (
    ComparabilityStatus,
    ComparisonDimension,
    ComparisonRequest,
    ComparisonStatus,
    FindingStatus,
)
from app.models.rag import RAGSource

PAPER_A = "a" * 64
PAPER_B = "b" * 64

ARCH = ComparisonDimension.ARCHITECTURE
METHOD = ComparisonDimension.METHODOLOGY


@pytest.fixture
def assessor():
    return ComparisonEvidenceAssessor()


@pytest.fixture
def request_data():
    return ComparisonRequest(
        query="Compare the selected research papers.",
        document_ids=[PAPER_A, PAPER_B],
        dimensions=[ARCH],
    )


def make_context(
    include_a=True,
    include_b=True,
    dimension_a=ARCH,
    dimension_b=ARCH,
):
    sources = []
    mappings = []
    summaries = []

    for document_id, included, dimension in [
        (PAPER_A, include_a, dimension_a),
        (PAPER_B, include_b, dimension_b),
    ]:
        if included:
            source_id = len(sources) + 1

            sources.append(
                RAGSource(
                    source_id=source_id,
                    chunk_id=f"chunk-{source_id}",
                    document_id=document_id,
                    filename=f"{document_id[0]}.pdf",
                    page_number=1,
                    text="Synthetic research evidence.",
                    score=0.9,
                    citation=f"Source {source_id}",
                )
            )

            mappings.append(
                ContextSourceMapping(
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
            )

        summaries.append(
            PaperContextSummary(
                document_id=document_id,
                allocated_chunks=int(included),
                context_chunks=int(included),
                character_budget=1000,
                used_characters=100 if included else 0,
                covered_dimensions=([dimension] if included else []),
                missing_dimensions=([] if included else [ARCH]),
            )
        )

    return ComparisonContextResult(
        context="{}",
        sources=sources,
        source_mappings=mappings,
        paper_summaries=summaries,
        max_context_chars=24000,
        context_build_time_ms=1.0,
    )


def make_generation(
    supported_a=True,
    supported_b=True,
    comparability=ComparabilityStatus.COMPARABLE,
    source_a=1,
    source_b=2,
):
    findings = []

    for document_id, supported, source_id in [
        (PAPER_A, supported_a, source_a),
        (PAPER_B, supported_b, source_b),
    ]:
        findings.append(
            {
                "document_id": document_id,
                "status": ("supported" if supported else "insufficient_evidence"),
                "finding": (
                    "Supported scientific finding."
                    if supported
                    else "Insufficient evidence."
                ),
                "source_ids": ([source_id] if supported else []),
            }
        )

    synthesis_ids = []

    if comparability != ComparabilityStatus.INSUFFICIENT_EVIDENCE:
        synthesis_ids = [
            source_id for finding in findings for source_id in finding["source_ids"]
        ]

    return GeneratedComparison.model_validate(
        {
            "comparisons": [
                {
                    "dimension": ARCH,
                    "findings": findings,
                    "comparability": comparability,
                    "synthesis": "Scientific comparison.",
                    "source_ids": synthesis_ids,
                    "limitations": (
                        []
                        if comparability == ComparabilityStatus.COMPARABLE
                        else ["Experimental conditions differ."]
                    ),
                }
            ],
            "summary": "Research comparison.",
            "limitations": [],
        }
    )


def test_complete_comparison(assessor, request_data):
    result = assessor.assess(
        request_data,
        make_context(),
        make_generation(),
    )

    assert result.status == ComparisonStatus.ANSWERED
    assert result.supported_findings == 2
    assert result.evidence_coverage == 1.0
    assert result.cited_source_ids == [1, 2]
    assert result.dimension_mismatches == 0
    assert result.limitations == []
    assert result.assessment_time_ms >= 0


@pytest.mark.parametrize(
    "comparability",
    [
        ComparabilityStatus.PARTIALLY_COMPARABLE,
        ComparabilityStatus.NOT_COMPARABLE,
        ComparabilityStatus.INSUFFICIENT_EVIDENCE,
    ],
)
def test_restricted_comparison(
    assessor,
    request_data,
    comparability,
):
    result = assessor.assess(
        request_data,
        make_context(),
        make_generation(comparability=comparability),
    )

    assert result.status == ComparisonStatus.PARTIAL
    assert result.supported_findings == 2
    assert result.comparable_dimensions == 0
    assert result.limitations


def test_missing_paper_context(assessor, request_data):
    result = assessor.assess(
        request_data,
        make_context(include_b=False),
        make_generation(
            supported_b=False,
            comparability=ComparabilityStatus.INSUFFICIENT_EVIDENCE,
        ),
    )

    finding = result.assessments[0].findings[1]

    assert result.status == ComparisonStatus.PARTIAL
    assert result.evidence_coverage == 0.5
    assert finding.gap_reason == EvidenceGapReason.NO_PAPER_CONTEXT
    assert finding.paper_context_chunks == 0
    assert result.cited_source_ids == [1]
    assert any("P2 / architecture" in item for item in result.limitations)


def test_missing_dimension_context(assessor, request_data):
    request_data.dimensions = [ARCH, METHOD]

    generated = make_generation(
        supported_b=False,
        comparability=ComparabilityStatus.INSUFFICIENT_EVIDENCE,
    )

    second = make_generation(
        supported_a=False,
        comparability=ComparabilityStatus.INSUFFICIENT_EVIDENCE,
    ).comparisons[0]

    second.dimension = METHOD
    generated.comparisons.append(second)

    result = assessor.assess(
        request_data,
        make_context(dimension_b=METHOD),
        generated,
    )

    assert result.status == ComparisonStatus.PARTIAL
    assert result.expected_findings == 4
    assert result.supported_findings == 2

    missing = result.assessments[0].findings[1]

    assert missing.paper_context_chunks == 1
    assert missing.dimension_context_chunks == 0
    assert missing.gap_reason == EvidenceGapReason.NO_DIMENSION_CONTEXT


def test_insufficient_relevant_evidence(
    assessor,
    request_data,
):
    result = assessor.assess(
        request_data,
        make_context(),
        make_generation(
            supported_b=False,
            comparability=ComparabilityStatus.INSUFFICIENT_EVIDENCE,
        ),
    )

    finding = result.assessments[0].findings[1]

    assert finding.paper_context_chunks == 1
    assert finding.dimension_context_chunks == 1
    assert finding.gap_reason == (EvidenceGapReason.INSUFFICIENT_RELEVANT_EVIDENCE)


@pytest.mark.parametrize("include_context", [True, False])
def test_complete_abstention(
    assessor,
    request_data,
    include_context,
):
    result = assessor.assess(
        request_data,
        make_context(
            include_a=include_context,
            include_b=include_context,
        ),
        make_generation(
            supported_a=False,
            supported_b=False,
            comparability=ComparabilityStatus.INSUFFICIENT_EVIDENCE,
        ),
    )

    assert result.status == ComparisonStatus.INSUFFICIENT_EVIDENCE
    assert result.supported_findings == 0
    assert result.missing_findings == 2
    assert result.cited_source_ids == []


def test_invalid_citations_fail_closed(
    assessor,
    request_data,
):
    generated = make_generation()
    generated.comparisons[0].findings[0].source_ids = [2]

    result = assessor.assess(
        request_data,
        make_context(),
        generated,
    )

    assert result.status == ComparisonStatus.INVALID_CITATIONS
    assert result.assessments == []
    assert result.cited_source_ids == []
    assert result.unassessed_findings == 2


def test_corrupted_context_fail_closed(
    assessor,
    request_data,
):
    context = make_context()
    context.source_mappings.pop()

    result = assessor.assess(
        request_data,
        context,
        make_generation(),
    )

    assert result.status == ComparisonStatus.INVALID_CITATIONS
    assert result.assessments == []


def test_cross_dimension_evidence(
    assessor,
    request_data,
):
    request_data.dimensions = [ARCH, METHOD]

    generated = make_generation()

    second = generated.comparisons[0].model_copy(deep=True)
    second.dimension = METHOD
    generated.comparisons.append(second)

    result = assessor.assess(
        request_data,
        make_context(),
        generated,
    )

    assert result.status == ComparisonStatus.ANSWERED
    assert result.dimension_mismatches == 2
    assert result.supported_findings == 4

    finding = result.assessments[1].findings[0]

    assert finding.dimension_context_chunks == 0
    assert finding.gap_reason == EvidenceGapReason.NONE


@pytest.mark.parametrize(
    ("status", "paper_chunks", "dimension_chunks", "expected"),
    [
        (
            FindingStatus.SUPPORTED,
            3,
            2,
            EvidenceGapReason.NONE,
        ),
        (
            FindingStatus.INSUFFICIENT_EVIDENCE,
            0,
            0,
            EvidenceGapReason.NO_PAPER_CONTEXT,
        ),
        (
            FindingStatus.INSUFFICIENT_EVIDENCE,
            3,
            0,
            EvidenceGapReason.NO_DIMENSION_CONTEXT,
        ),
        (
            FindingStatus.INSUFFICIENT_EVIDENCE,
            3,
            2,
            EvidenceGapReason.INSUFFICIENT_RELEVANT_EVIDENCE,
        ),
    ],
)
def test_gap_classification(
    assessor,
    status,
    paper_chunks,
    dimension_chunks,
    expected,
):
    assert (
        assessor.classify_gap(
            status,
            paper_chunks,
            dimension_chunks,
        )
        == expected
    )


def test_context_counts(assessor):
    papers, dimensions = assessor.build_context_counts(make_context())

    assert papers[PAPER_A] == 1
    assert papers[PAPER_B] == 1
    assert dimensions[(PAPER_A, ARCH)] == 1
    assert dimensions[(PAPER_B, METHOD)] == 0


def test_context_counts_empty(assessor):
    papers, dimensions = assessor.build_context_counts(
        make_context(
            include_a=False,
            include_b=False,
        )
    )

    assert not papers
    assert not dimensions


def test_limitation_deduplication(assessor):
    result = assessor.deduplicate_limitations(
        [
            "Different datasets.",
            "different datasets.",
            "  Different   datasets. ",
            "",
            "   ",
            "Different hardware.",
        ]
    )

    assert result == [
        "Different datasets.",
        "Different hardware.",
    ]


def test_limitation_count_limit(assessor):
    result = assessor.deduplicate_limitations(
        [f"Limitation {index}" for index in range(30)]
    )

    assert len(result) == 20
    assert result[0] == "Limitation 0"
    assert result[-1] == "Limitation 19"


def test_limitation_aggregation(assessor, request_data):
    generated = make_generation(comparability=ComparabilityStatus.NOT_COMPARABLE)

    generated.limitations = [
        "Different datasets.",
        "Experimental conditions differ.",
    ]

    result = assessor.assess(
        request_data,
        make_context(),
        generated,
    )

    assert result.limitations == [
        "Different datasets.",
        "Experimental conditions differ.",
    ]


def test_not_comparable_requires_two_supported_papers(
    assessor,
    request_data,
):
    generated = make_generation(
        supported_b=False,
        comparability=ComparabilityStatus.NOT_COMPARABLE,
    )

    with pytest.raises(
        ComparisonEvidenceError,
        match="at least two supported papers",
    ):
        assessor.assess(
            request_data,
            make_context(),
            generated,
        )


def test_comparable_requires_all_supported_papers(
    assessor,
    request_data,
):
    generated = make_generation(
        supported_b=False,
        comparability=ComparabilityStatus.INSUFFICIENT_EVIDENCE,
    )

    comparison = generated.comparisons[0]

    papers, dimensions = assessor.build_context_counts(make_context())

    findings = [
        assessor.assess_finding(
            finding,
            ARCH,
            papers,
            dimensions,
        )
        for finding in comparison.findings
    ]

    comparison.comparability = ComparabilityStatus.COMPARABLE

    with pytest.raises(
        ComparisonEvidenceError,
        match="every selected paper",
    ):
        assessor.validate_comparability(
            comparison,
            findings,
        )


def test_restricted_comparison_requires_limitations(
    assessor,
    request_data,
):
    generated = make_generation(comparability=ComparabilityStatus.NOT_COMPARABLE)

    generated.comparisons[0].limitations = []

    with pytest.raises(
        ComparisonEvidenceError,
        match="explicit limitation",
    ):
        assessor.assess(
            request_data,
            make_context(),
            generated,
        )


def test_injected_citation_validator():
    from app.comparison.citation_validator import (
        ComparisonCitationValidator,
    )

    validator = ComparisonCitationValidator()

    assessor = ComparisonEvidenceAssessor(citation_validator=validator)

    assert assessor.citation_validator is validator


def test_deterministic_assessment(assessor, request_data):
    context = make_context()
    generated = make_generation()

    first = assessor.assess(
        request_data,
        context,
        generated,
    )

    second = assessor.assess(
        request_data,
        context,
        generated,
    )

    assert first.model_dump(exclude={"assessment_time_ms"}) == second.model_dump(
        exclude={"assessment_time_ms"}
    )


def test_assessment_does_not_mutate_inputs(
    assessor,
    request_data,
):
    context = make_context()
    generated = make_generation()

    before = (
        request_data.model_dump(),
        context.model_dump(),
        generated.model_dump(),
    )

    assessor.assess(
        request_data,
        context,
        generated,
    )

    after = (
        request_data.model_dump(),
        context.model_dump(),
        generated.model_dump(),
    )

    assert before == after
