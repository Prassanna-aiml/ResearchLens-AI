import logging
from collections import Counter
from time import perf_counter
from typing import ClassVar

from app.comparison.citation_validator import (
    ComparisonCitationValidator,
)
from app.comparison.context_builder import (
    ComparisonContextResult,
)
from app.comparison.evidence_assessment_models import (
    ComparisonEvidenceAssessment,
    DimensionEvidenceAssessment,
    EvidenceGapReason,
    PaperFindingAssessment,
)
from app.comparison.generation_models import (
    GeneratedComparison,
)
from app.models.comparison import (
    ComparabilityStatus,
    ComparisonDimension,
    ComparisonRequest,
    ComparisonStatus,
    DimensionComparison,
    FindingStatus,
    PaperFinding,
)

logger = logging.getLogger(__name__)


class ComparisonEvidenceError(RuntimeError):
    """Raised when scientific evidence contracts are inconsistent."""


class ComparisonEvidenceAssessor:
    """Assess validated scientific comparison evidence."""

    MAX_LIMITATIONS = 20

    GAP_DESCRIPTIONS: ClassVar[dict[EvidenceGapReason, str]] = {
        EvidenceGapReason.NO_PAPER_CONTEXT: (
            "No context evidence was available for this paper."
        ),
        EvidenceGapReason.NO_DIMENSION_CONTEXT: (
            "No context evidence was retrieved specifically "
            "for this comparison dimension."
        ),
        EvidenceGapReason.INSUFFICIENT_RELEVANT_EVIDENCE: (
            "Available context did not establish a supported finding."
        ),
    }

    def __init__(
        self,
        citation_validator: ComparisonCitationValidator | None = None,
    ):
        self.citation_validator = (
            citation_validator
            if citation_validator is not None
            else ComparisonCitationValidator()
        )

    @staticmethod
    def build_context_counts(
        context: ComparisonContextResult,
    ) -> tuple[
        Counter[str],
        Counter[tuple[str, ComparisonDimension]],
    ]:
        paper_counts: Counter[str] = Counter()

        dimension_counts: Counter[tuple[str, ComparisonDimension]] = Counter()

        for source in context.sources:
            paper_counts[source.document_id] += 1

        for mapping in context.source_mappings:
            for dimension in mapping.dimensions:
                dimension_counts[(mapping.document_id, dimension)] += 1

        return paper_counts, dimension_counts

    @staticmethod
    def classify_gap(
        finding_status: FindingStatus,
        paper_chunks: int,
        dimension_chunks: int,
    ) -> EvidenceGapReason:
        if finding_status == FindingStatus.SUPPORTED:
            return EvidenceGapReason.NONE

        if paper_chunks == 0:
            return EvidenceGapReason.NO_PAPER_CONTEXT

        if dimension_chunks == 0:
            return EvidenceGapReason.NO_DIMENSION_CONTEXT

        return EvidenceGapReason.INSUFFICIENT_RELEVANT_EVIDENCE

    def assess_finding(
        self,
        finding: PaperFinding,
        dimension: ComparisonDimension,
        paper_counts: Counter[str],
        dimension_counts: Counter[tuple[str, ComparisonDimension]],
    ) -> PaperFindingAssessment:
        paper_chunks = paper_counts[finding.document_id]

        dimension_chunks = dimension_counts[(finding.document_id, dimension)]

        return PaperFindingAssessment(
            document_id=finding.document_id,
            dimension=dimension,
            finding_status=finding.status,
            paper_context_chunks=paper_chunks,
            dimension_context_chunks=dimension_chunks,
            cited_source_ids=list(finding.source_ids),
            gap_reason=self.classify_gap(
                finding.status,
                paper_chunks,
                dimension_chunks,
            ),
        )

    @classmethod
    def deduplicate_limitations(
        cls,
        limitations: list[str],
    ) -> list[str]:
        unique = []
        seen = set()

        for limitation in limitations:
            normalized = " ".join(limitation.split())

            if not normalized:
                continue

            key = normalized.casefold()

            if key in seen:
                continue

            seen.add(key)
            unique.append(normalized)

            if len(unique) >= cls.MAX_LIMITATIONS:
                break

        return unique

    @staticmethod
    def validate_comparability(
        comparison: DimensionComparison,
        findings: list[PaperFindingAssessment],
    ) -> None:
        supported = sum(finding.is_supported for finding in findings)

        if (
            comparison.comparability == ComparabilityStatus.COMPARABLE
            and supported != len(findings)
        ):
            raise ComparisonEvidenceError(
                "Comparable dimension lacks supported findings "
                "for every selected paper."
            )

        if (
            comparison.comparability
            in {
                ComparabilityStatus.PARTIALLY_COMPARABLE,
                ComparabilityStatus.NOT_COMPARABLE,
            }
            and supported < 2
        ):
            raise ComparisonEvidenceError(
                "Comparability classification requires at least two supported papers."
            )

        if comparison.comparability != ComparabilityStatus.COMPARABLE and not any(
            limitation.strip() for limitation in comparison.limitations
        ):
            raise ComparisonEvidenceError(
                "Restricted comparison lacks an explicit limitation."
            )

    def assess_dimension(
        self,
        comparison: DimensionComparison,
        paper_counts: Counter[str],
        dimension_counts: Counter[tuple[str, ComparisonDimension]],
    ) -> DimensionEvidenceAssessment:
        findings = [
            self.assess_finding(
                finding,
                comparison.dimension,
                paper_counts,
                dimension_counts,
            )
            for finding in comparison.findings
        ]

        self.validate_comparability(
            comparison,
            findings,
        )

        return DimensionEvidenceAssessment(
            dimension=comparison.dimension,
            comparability=comparison.comparability,
            findings=findings,
            limitations=self.deduplicate_limitations(comparison.limitations),
        )

    @staticmethod
    def resolve_status(
        assessments: list[DimensionEvidenceAssessment],
    ) -> ComparisonStatus:
        if not any(assessment.supported_papers for assessment in assessments):
            return ComparisonStatus.INSUFFICIENT_EVIDENCE

        if all(assessment.fully_comparable for assessment in assessments):
            return ComparisonStatus.ANSWERED

        return ComparisonStatus.PARTIAL

    def collect_limitations(
        self,
        request: ComparisonRequest,
        generated: GeneratedComparison,
        assessments: list[DimensionEvidenceAssessment],
    ) -> list[str]:
        paper_labels = {
            document_id: f"P{index}"
            for index, document_id in enumerate(
                request.document_ids,
                start=1,
            )
        }

        limitations = []

        for assessment in assessments:
            for finding in assessment.findings:
                if finding.gap_reason == EvidenceGapReason.NONE:
                    continue

                description = self.GAP_DESCRIPTIONS[finding.gap_reason]

                label = paper_labels[finding.document_id]

                limitations.append(
                    f"{label} / {assessment.dimension.value}: {description}"
                )

        limitations.extend(generated.limitations)

        for assessment in assessments:
            limitations.extend(assessment.limitations)

        return self.deduplicate_limitations(limitations)

    def assess(
        self,
        request: ComparisonRequest,
        context: ComparisonContextResult,
        generated: GeneratedComparison,
    ) -> ComparisonEvidenceAssessment:
        started = perf_counter()

        validation = self.citation_validator.validate(
            request,
            context,
            generated,
        )

        if not validation.is_valid:
            codes = sorted({issue.code.value for issue in validation.issues})
            logger.warning(
                "Comparison citation validation rejected: %s", ", ".join(codes)
            )
            return ComparisonEvidenceAssessment(
                status=ComparisonStatus.INVALID_CITATIONS,
                document_ids=list(request.document_ids),
                dimensions=list(request.dimensions),
                limitations=["Generated comparison failed citation validation."],
                assessment_time_ms=(perf_counter() - started) * 1000,
            )

        paper_counts, dimension_counts = self.build_context_counts(context)

        assessments = [
            self.assess_dimension(
                comparison,
                paper_counts,
                dimension_counts,
            )
            for comparison in generated.comparisons
        ]

        status = self.resolve_status(assessments)

        limitations = self.collect_limitations(
            request,
            generated,
            assessments,
        )

        return ComparisonEvidenceAssessment(
            status=status,
            document_ids=list(request.document_ids),
            dimensions=list(request.dimensions),
            assessments=assessments,
            cited_source_ids=list(validation.cited_source_ids),
            limitations=limitations,
            dimension_mismatches=(validation.dimension_mismatches),
            assessment_time_ms=(perf_counter() - started) * 1000,
        )
