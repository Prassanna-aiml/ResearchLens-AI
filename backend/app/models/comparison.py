from enum import Enum
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from app.core.config import settings
from app.models.rag import (
    RAGSource,
    RetrievalStrategy,
    TokenUsage,
)

DocumentID = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        pattern=r"^[a-f0-9]{64}$",
    ),
]

PositiveSourceID = Annotated[
    int,
    Field(strict=True, ge=1),
]

Duration = Annotated[
    float,
    Field(ge=0, allow_inf_nan=False),
]


class ComparisonModel(BaseModel):
    """Base model for strict comparison contracts."""

    model_config = ConfigDict(extra="forbid")


class ComparisonDimension(str, Enum):
    ARCHITECTURE = "architecture"
    METHODOLOGY = "methodology"
    CONTRIBUTIONS = "contributions"
    EXPERIMENTAL_RESULTS = "experimental_results"
    COMPUTATIONAL_COMPLEXITY = "computational_complexity"
    MEMORY_EFFICIENCY = "memory_efficiency"
    LIMITATIONS = "limitations"
    RESEARCH_GAPS = "research_gaps"


class FindingStatus(str, Enum):
    SUPPORTED = "supported"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class ComparabilityStatus(str, Enum):
    COMPARABLE = "comparable"
    PARTIALLY_COMPARABLE = "partially_comparable"
    NOT_COMPARABLE = "not_comparable"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class ComparisonStatus(str, Enum):
    ANSWERED = "answered"
    PARTIAL = "partial"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    INVALID_CITATIONS = "invalid_citations"


class ComparisonRequest(ComparisonModel):
    """Request for evidence-grounded multi-paper comparison."""

    query: str = Field(
        min_length=1,
        max_length=2000,
    )

    document_ids: list[DocumentID] = Field(
        min_length=2,
        max_length=5,
    )

    dimensions: list[ComparisonDimension] = Field(
        default_factory=lambda: [
            ComparisonDimension.ARCHITECTURE,
            ComparisonDimension.METHODOLOGY,
            ComparisonDimension.CONTRIBUTIONS,
            ComparisonDimension.LIMITATIONS,
        ],
        min_length=1,
        max_length=8,
    )

    retrieval_strategy: RetrievalStrategy = "reranked"

    top_k_per_paper: int = Field(
        default=5,
        strict=True,
        ge=1,
        le=10,
    )

    score_threshold: float = Field(
        default=settings.RETRIEVAL_SCORE_THRESHOLD,
        ge=-1,
        le=1,
        allow_inf_nan=False,
    )

    @field_validator("query", mode="before")
    @classmethod
    def normalize_query(cls, value):
        if isinstance(value, str):
            return value.strip()

        return value

    @field_validator("document_ids")
    @classmethod
    def validate_document_ids(cls, value):
        if len(value) != len(set(value)):
            raise ValueError("Comparison requires distinct document IDs.")

        return value

    @field_validator("dimensions")
    @classmethod
    def validate_dimensions(cls, value):
        if len(value) != len(set(value)):
            raise ValueError("Comparison dimensions must be unique.")

        return value


class ComparisonPaper(ComparisonModel):
    """Identity of an indexed research paper."""

    document_id: DocumentID

    filename: str = Field(
        min_length=1,
        max_length=1024,
    )

    indexed_chunks: int = Field(ge=1)


class PaperEvidenceSummary(ComparisonModel):
    """Retrieval and context coverage for one paper."""

    document_id: DocumentID

    retrieved_chunks: int = Field(ge=0)

    context_chunks: int = Field(ge=0)

    cited_chunks: int = Field(ge=0)

    retrieval_time_ms: Duration = 0

    @model_validator(mode="after")
    def validate_counts(self):
        if self.context_chunks > self.retrieved_chunks:
            raise ValueError("Context chunks cannot exceed retrieved chunks.")

        if self.cited_chunks > self.context_chunks:
            raise ValueError("Cited chunks cannot exceed context chunks.")

        return self


class PaperFinding(ComparisonModel):
    """Evidence-grounded finding for one paper and dimension."""

    document_id: DocumentID

    status: FindingStatus

    finding: str = Field(
        min_length=1,
        max_length=6000,
    )

    source_ids: list[PositiveSourceID] = Field(
        default_factory=list,
        max_length=50,
    )

    @field_validator("finding")
    @classmethod
    def validate_finding(cls, value):
        value = value.strip()

        if not value:
            raise ValueError("Finding cannot be empty.")

        return value

    @model_validator(mode="after")
    def validate_evidence(self):
        if len(self.source_ids) != len(set(self.source_ids)):
            raise ValueError("Source IDs must be unique.")

        if self.status == FindingStatus.SUPPORTED:
            if not self.source_ids:
                raise ValueError("Supported findings require citations.")

        elif self.source_ids:
            raise ValueError("Unsupported findings cannot contain source IDs.")

        return self


class DimensionComparison(ComparisonModel):
    """Comparison across papers for a single dimension."""

    dimension: ComparisonDimension

    findings: list[PaperFinding] = Field(
        min_length=2,
        max_length=5,
    )

    comparability: ComparabilityStatus

    synthesis: str = Field(
        min_length=1,
        max_length=6000,
    )

    source_ids: list[PositiveSourceID] = Field(
        default_factory=list,
        max_length=50,
    )

    limitations: list[str] = Field(
        default_factory=list,
        max_length=20,
    )

    @model_validator(mode="after")
    def validate_comparison(self):
        document_ids = [finding.document_id for finding in self.findings]

        if len(document_ids) != len(set(document_ids)):
            raise ValueError("Each paper must have exactly one finding.")

        if len(self.source_ids) != len(set(self.source_ids)):
            raise ValueError("Synthesis source IDs must be unique.")

        supported = [
            finding
            for finding in self.findings
            if finding.status == FindingStatus.SUPPORTED
        ]

        finding_source_ids = {
            source_id for finding in supported for source_id in finding.source_ids
        }

        if not set(self.source_ids).issubset(finding_source_ids):
            raise ValueError("Synthesis citations must reference finding evidence.")

        if self.comparability == ComparabilityStatus.COMPARABLE and len(
            supported
        ) != len(self.findings):
            raise ValueError("Comparable dimensions require evidence for every paper.")

        if self.comparability in {
            ComparabilityStatus.COMPARABLE,
            ComparabilityStatus.PARTIALLY_COMPARABLE,
        }:
            if len(supported) < 2:
                raise ValueError("Comparison requires two supported findings.")

            cited_papers = {
                finding.document_id
                for finding in supported
                if set(finding.source_ids).intersection(self.source_ids)
            }

            if len(cited_papers) < 2:
                raise ValueError("Synthesis must cite at least two papers.")

        if (
            self.comparability == ComparabilityStatus.INSUFFICIENT_EVIDENCE
            and self.source_ids
        ):
            raise ValueError(
                "Insufficient comparison evidence cannot contain synthesis citations."
            )

        if self.comparability != ComparabilityStatus.COMPARABLE and not any(
            limitation.strip() for limitation in self.limitations
        ):
            raise ValueError("Non-comparable dimensions require limitations.")

        return self


class ComparisonResponse(ComparisonModel):
    exchange_id: str | None = None
    """Validated, structured multi-paper research response."""

    question: str = Field(min_length=1)

    status: ComparisonStatus

    model: str = Field(min_length=1)

    retrieval_strategy: RetrievalStrategy

    papers: list[ComparisonPaper] = Field(
        min_length=2,
        max_length=5,
    )

    dimensions: list[ComparisonDimension] = Field(
        min_length=1,
        max_length=8,
    )

    comparisons: list[DimensionComparison] = Field(
        default_factory=list,
        max_length=8,
    )

    evidence: list[PaperEvidenceSummary] = Field(
        min_length=2,
        max_length=5,
    )

    sources: list[RAGSource] = Field(
        default_factory=list,
        max_length=50,
    )

    summary: str = Field(min_length=1)

    limitations: list[str] = Field(
        default_factory=list,
        max_length=20,
    )

    retrieval_time_ms: Duration = 0

    generation_time_ms: Duration = 0

    total_time_ms: Duration = 0

    generation_performed: bool = False

    usage: TokenUsage = Field(default_factory=TokenUsage)

    @model_validator(mode="after")
    def validate_response(self):
        paper_ids = [paper.document_id for paper in self.papers]

        if len(paper_ids) != len(set(paper_ids)):
            raise ValueError("Duplicate paper identities.")

        paper_id_set = set(paper_ids)

        evidence_ids = [item.document_id for item in self.evidence]

        if len(evidence_ids) != len(paper_ids) or set(evidence_ids) != paper_id_set:
            raise ValueError("Evidence summaries must cover every paper exactly once.")

        if len(self.dimensions) != len(set(self.dimensions)):
            raise ValueError("Duplicate requested dimensions.")

        comparison_dimensions = [
            comparison.dimension for comparison in self.comparisons
        ]

        if len(comparison_dimensions) != len(set(comparison_dimensions)):
            raise ValueError("Duplicate comparison dimensions.")

        if not set(comparison_dimensions).issubset(self.dimensions):
            raise ValueError("Unexpected comparison dimension.")

        source_map = {source.source_id: source for source in self.sources}

        if len(source_map) != len(self.sources):
            raise ValueError("Duplicate source identifiers.")

        for source in self.sources:
            if source.document_id not in paper_id_set:
                raise ValueError("Source belongs to an unselected paper.")

        cited_ids = set()
        supported_count = 0

        for comparison in self.comparisons:
            finding_papers = {finding.document_id for finding in comparison.findings}

            if finding_papers != paper_id_set:
                raise ValueError("Each dimension must cover every selected paper.")

            for finding in comparison.findings:
                if finding.status == FindingStatus.SUPPORTED:
                    supported_count += 1

                for source_id in finding.source_ids:
                    source = source_map.get(source_id)

                    if source is None:
                        raise ValueError("Finding cites unavailable evidence.")

                    if source.document_id != finding.document_id:
                        raise ValueError("Finding cites evidence from another paper.")

                    cited_ids.add(source_id)

            cited_ids.update(comparison.source_ids)

        if cited_ids != set(source_map):
            raise ValueError("Returned sources must match cited source IDs.")

        for item in self.evidence:
            cited_count = sum(
                source.document_id == item.document_id for source in self.sources
            )

            if item.cited_chunks != cited_count:
                raise ValueError("Evidence summary citation count mismatch.")

        if self.status in {
            ComparisonStatus.ANSWERED,
            ComparisonStatus.PARTIAL,
        }:
            if not self.generation_performed:
                raise ValueError("Answered comparisons require generation.")

            if not supported_count:
                raise ValueError("Answered comparisons require supported findings.")

            if set(comparison_dimensions) != set(self.dimensions):
                raise ValueError("Every requested dimension must be represented.")

            fully_comparable = all(
                comparison.comparability == ComparabilityStatus.COMPARABLE
                for comparison in self.comparisons
            )

            if self.status == ComparisonStatus.ANSWERED:
                if not fully_comparable:
                    raise ValueError("Complete answers require comparable dimensions.")

            elif fully_comparable:
                raise ValueError("Fully comparable responses must be answered.")

        else:
            if supported_count or self.sources:
                raise ValueError(
                    "Unsuccessful comparisons cannot expose "
                    "supported findings or cited sources."
                )

            if self.status == ComparisonStatus.INVALID_CITATIONS and self.comparisons:
                raise ValueError("Invalid generated comparisons must be discarded.")

        return self
