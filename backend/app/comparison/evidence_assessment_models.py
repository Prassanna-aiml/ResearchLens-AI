from enum import Enum

from pydantic import Field, model_validator

from app.models.comparison import (
    ComparabilityStatus,
    ComparisonDimension,
    ComparisonModel,
    ComparisonStatus,
    DocumentID,
    Duration,
    FindingStatus,
    PositiveSourceID,
)


class EvidenceGapReason(str, Enum):
    """Reason for an unsupported paper-specific finding."""

    NONE = "none"
    NO_PAPER_CONTEXT = "no_paper_context"
    NO_DIMENSION_CONTEXT = "no_dimension_context"
    INSUFFICIENT_RELEVANT_EVIDENCE = "insufficient_relevant_evidence"


class PaperFindingAssessment(ComparisonModel):
    """Evidence assessment for one paper and dimension."""

    document_id: DocumentID

    dimension: ComparisonDimension

    finding_status: FindingStatus

    paper_context_chunks: int = Field(ge=0)

    dimension_context_chunks: int = Field(ge=0)

    cited_source_ids: list[PositiveSourceID] = Field(
        default_factory=list,
        max_length=50,
    )

    gap_reason: EvidenceGapReason = EvidenceGapReason.NONE

    @property
    def is_supported(self) -> bool:
        return self.finding_status == FindingStatus.SUPPORTED

    @property
    def has_dimension_context(self) -> bool:
        return self.dimension_context_chunks > 0

    @model_validator(mode="after")
    def validate_assessment(self):
        if self.dimension_context_chunks > self.paper_context_chunks:
            raise ValueError("Dimension context cannot exceed paper context.")

        if len(self.cited_source_ids) != len(set(self.cited_source_ids)):
            raise ValueError("Duplicate cited source IDs.")

        if len(self.cited_source_ids) > self.paper_context_chunks:
            raise ValueError("Cited sources cannot exceed paper context.")

        if self.is_supported:
            if not self.cited_source_ids:
                raise ValueError("Supported assessments require citations.")

            if self.gap_reason != EvidenceGapReason.NONE:
                raise ValueError("Supported assessments cannot have an evidence gap.")

        else:
            if self.cited_source_ids:
                raise ValueError("Unsupported assessments cannot contain citations.")

            if self.paper_context_chunks == 0:
                expected = EvidenceGapReason.NO_PAPER_CONTEXT

            elif self.dimension_context_chunks == 0:
                expected = EvidenceGapReason.NO_DIMENSION_CONTEXT

            else:
                expected = EvidenceGapReason.INSUFFICIENT_RELEVANT_EVIDENCE

            if self.gap_reason != expected:
                raise ValueError("Inconsistent evidence gap reason.")

        return self


class DimensionEvidenceAssessment(ComparisonModel):
    """Evidence coverage for a requested comparison dimension."""

    dimension: ComparisonDimension

    comparability: ComparabilityStatus

    findings: list[PaperFindingAssessment] = Field(
        min_length=2,
        max_length=5,
    )

    limitations: list[str] = Field(
        default_factory=list,
        max_length=20,
    )

    @property
    def total_papers(self) -> int:
        return len(self.findings)

    @property
    def supported_papers(self) -> int:
        return sum(item.is_supported for item in self.findings)

    @property
    def missing_papers(self) -> int:
        return self.total_papers - self.supported_papers

    @property
    def evidence_coverage(self) -> float:
        return self.supported_papers / self.total_papers

    @property
    def fully_comparable(self) -> bool:
        return self.comparability == ComparabilityStatus.COMPARABLE

    @model_validator(mode="after")
    def validate_assessment(self):
        document_ids = [item.document_id for item in self.findings]

        if len(document_ids) != len(set(document_ids)):
            raise ValueError("Duplicate paper assessments.")

        if any(item.dimension != self.dimension for item in self.findings):
            raise ValueError("Finding dimension mismatch.")

        if self.fully_comparable and self.missing_papers:
            raise ValueError("Comparable dimensions require every paper.")

        if (
            self.comparability
            in {
                ComparabilityStatus.PARTIALLY_COMPARABLE,
                ComparabilityStatus.NOT_COMPARABLE,
            }
            and self.supported_papers < 2
        ):
            raise ValueError(
                "Comparability classification requires at least two supported papers."
            )

        if not self.fully_comparable and not any(
            limitation.strip() for limitation in self.limitations
        ):
            raise ValueError("Restricted comparisons require limitations.")

        return self


class ComparisonEvidenceAssessment(ComparisonModel):
    """Backend-controlled scientific evidence assessment."""

    status: ComparisonStatus

    document_ids: list[DocumentID] = Field(
        min_length=2,
        max_length=5,
    )

    dimensions: list[ComparisonDimension] = Field(
        min_length=1,
        max_length=8,
    )

    assessments: list[DimensionEvidenceAssessment] = Field(
        default_factory=list,
        max_length=8,
    )

    cited_source_ids: list[PositiveSourceID] = Field(
        default_factory=list,
        max_length=50,
    )

    limitations: list[str] = Field(
        default_factory=list,
        max_length=20,
    )

    dimension_mismatches: int = Field(default=0, ge=0)

    assessment_time_ms: Duration = 0

    @property
    def expected_findings(self) -> int:
        return len(self.document_ids) * len(self.dimensions)

    @property
    def supported_findings(self) -> int:
        return sum(item.supported_papers for item in self.assessments)

    @property
    def missing_findings(self) -> int:
        return sum(item.missing_papers for item in self.assessments)

    @property
    def unassessed_findings(self) -> int:
        return self.expected_findings - self.supported_findings - self.missing_findings

    @property
    def comparable_dimensions(self) -> int:
        return sum(item.fully_comparable for item in self.assessments)

    @property
    def evidence_coverage(self) -> float:
        return self.supported_findings / self.expected_findings

    @model_validator(mode="after")
    def validate_assessment(self):
        if len(self.document_ids) != len(set(self.document_ids)):
            raise ValueError("Duplicate document IDs.")

        if len(self.dimensions) != len(set(self.dimensions)):
            raise ValueError("Duplicate dimensions.")

        if len(self.cited_source_ids) != len(set(self.cited_source_ids)):
            raise ValueError("Duplicate global citations.")

        if self.status == ComparisonStatus.INVALID_CITATIONS:
            if self.assessments or self.cited_source_ids:
                raise ValueError(
                    "Invalid citations cannot expose assessments or verified sources."
                )

            return self

        actual_dimensions = [item.dimension for item in self.assessments]

        if actual_dimensions != self.dimensions:
            raise ValueError("Assessments must cover every requested dimension.")

        source_ids = set()

        for assessment in self.assessments:
            actual_papers = [item.document_id for item in assessment.findings]

            if actual_papers != self.document_ids:
                raise ValueError("Assessments must preserve requested paper order.")

            for finding in assessment.findings:
                source_ids.update(finding.cited_source_ids)

        if source_ids != set(self.cited_source_ids):
            raise ValueError("Global citation coverage mismatch.")

        if not self.supported_findings:
            expected_status = ComparisonStatus.INSUFFICIENT_EVIDENCE

        elif self.comparable_dimensions == len(self.dimensions):
            expected_status = ComparisonStatus.ANSWERED

        else:
            expected_status = ComparisonStatus.PARTIAL

        if self.status != expected_status:
            raise ValueError("Inconsistent comparison status.")

        return self
