from dataclasses import dataclass
from enum import Enum

from app.comparison.context_builder import (
    ComparisonContextResult,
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


class ComparisonCitationErrorCode(str, Enum):
    INVALID_REGISTRY = "invalid_registry"
    DIMENSION_COVERAGE = "dimension_coverage"
    PAPER_COVERAGE = "paper_coverage"
    INVALID_SOURCE_ID = "invalid_source_id"
    UNKNOWN_SOURCE = "unknown_source"
    CROSS_PAPER_CITATION = "cross_paper_citation"
    MISSING_CITATIONS = "missing_citations"
    UNSUPPORTED_CITATIONS = "unsupported_citations"
    DUPLICATE_CITATIONS = "duplicate_citations"
    INVALID_SYNTHESIS = "invalid_synthesis"


@dataclass(frozen=True, slots=True)
class ComparisonCitationIssue:
    code: ComparisonCitationErrorCode
    message: str
    dimension: ComparisonDimension | None = None
    document_id: str | None = None
    source_id: int | None = None


@dataclass(frozen=True, slots=True)
class DimensionAlignmentDiagnostic:
    dimension: ComparisonDimension
    document_id: str
    source_id: int
    retrieved_dimensions: tuple[ComparisonDimension, ...]

    @property
    def is_aligned(self) -> bool:
        return self.dimension in self.retrieved_dimensions


@dataclass(frozen=True, slots=True)
class ComparisonCitationValidationResult:
    issues: tuple[ComparisonCitationIssue, ...] = ()
    cited_source_ids: tuple[int, ...] = ()
    diagnostics: tuple[DimensionAlignmentDiagnostic, ...] = ()

    @property
    def is_valid(self) -> bool:
        return not self.issues

    @property
    def aligned_citations(self) -> int:
        return sum(diagnostic.is_aligned for diagnostic in self.diagnostics)

    @property
    def dimension_mismatches(self) -> int:
        return sum(not diagnostic.is_aligned for diagnostic in self.diagnostics)

    @property
    def total_finding_citations(self) -> int:
        return len(self.diagnostics)


class ComparisonCitationValidator:
    """Validate structured multi-paper citations deterministically."""

    @staticmethod
    def valid_source_id(source_id: object) -> bool:
        return type(source_id) is int and source_id >= 1

    def validate_registry(
        self,
        request: ComparisonRequest,
        context: ComparisonContextResult,
    ) -> tuple[ComparisonCitationIssue, ...]:
        issues = []

        def reject(message: str) -> None:
            issues.append(
                ComparisonCitationIssue(
                    code=ComparisonCitationErrorCode.INVALID_REGISTRY,
                    message=message,
                )
            )

        expected_ids = list(range(1, len(context.sources) + 1))

        source_ids = [source.source_id for source in context.sources]

        mapping_ids = [mapping.source_id for mapping in context.source_mappings]

        if (
            not all(self.valid_source_id(value) for value in source_ids)
            or source_ids != expected_ids
        ):
            reject("Invalid or noncontiguous source registry IDs.")

        if (
            not all(self.valid_source_id(value) for value in mapping_ids)
            or mapping_ids != expected_ids
        ):
            reject("Invalid or inconsistent source mapping IDs.")

        paper_ids = [paper.document_id for paper in context.paper_summaries]

        if paper_ids != request.document_ids:
            reject("Context papers do not match requested papers.")

        selected_papers = set(request.document_ids)
        requested_dimensions = set(request.dimensions)

        for source in context.sources:
            if source.document_id not in selected_papers:
                reject("Registry contains an unselected paper.")

            if not source.text.strip():
                reject("Registry contains empty evidence.")

        if len(context.sources) == len(context.source_mappings):
            for source, mapping in zip(
                context.sources,
                context.source_mappings,
                strict=True,
            ):
                if source.document_id != mapping.document_id:
                    reject("Source mapping ownership mismatch.")

                dimensions = mapping.dimensions

                if (
                    not dimensions
                    or len(dimensions) != len(set(dimensions))
                    or not set(dimensions).issubset(requested_dimensions)
                ):
                    reject("Invalid source dimension mapping.")

        for paper in context.paper_summaries:
            count = sum(
                source.document_id == paper.document_id for source in context.sources
            )

            if count != paper.context_chunks:
                reject("Paper source count mismatch.")

        if len(context.context) > context.max_context_chars:
            reject("Context character budget exceeded.")

        return tuple(issues)

    def validate(
        self,
        request: ComparisonRequest,
        context: ComparisonContextResult,
        generated: GeneratedComparison,
    ) -> ComparisonCitationValidationResult:
        registry_issues = self.validate_registry(
            request,
            context,
        )

        if registry_issues:
            return ComparisonCitationValidationResult(
                issues=registry_issues,
            )

        issues: list[ComparisonCitationIssue] = []
        diagnostics: list[DimensionAlignmentDiagnostic] = []
        cited_ids: set[int] = set()

        registry = {source.source_id: source for source in context.sources}

        mappings = {mapping.source_id: mapping for mapping in context.source_mappings}

        def reject(
            code: ComparisonCitationErrorCode,
            message: str,
            dimension: ComparisonDimension | None = None,
            document_id: str | None = None,
            source_id: int | None = None,
        ) -> None:
            issues.append(
                ComparisonCitationIssue(
                    code=code,
                    message=message,
                    dimension=dimension,
                    document_id=document_id,
                    source_id=source_id,
                )
            )

        actual_dimensions = [item.dimension for item in generated.comparisons]

        if actual_dimensions != request.dimensions:
            reject(
                ComparisonCitationErrorCode.DIMENSION_COVERAGE,
                "Generated dimensions do not match the request.",
            )

        for comparison in generated.comparisons:
            dimension = comparison.dimension

            actual_papers = [finding.document_id for finding in comparison.findings]

            if actual_papers != request.document_ids:
                reject(
                    ComparisonCitationErrorCode.PAPER_COVERAGE,
                    "Generated findings do not match selected papers.",
                    dimension,
                )

            finding_evidence: set[int] = set()
            supported_papers: set[str] = set()

            for finding in comparison.findings:
                document_id = finding.document_id
                source_ids = finding.source_ids

                supported = finding.status == FindingStatus.SUPPORTED

                if supported:
                    supported_papers.add(document_id)

                    if not source_ids:
                        reject(
                            ComparisonCitationErrorCode.MISSING_CITATIONS,
                            "Supported finding has no citations.",
                            dimension,
                            document_id,
                        )

                elif source_ids:
                    reject(
                        ComparisonCitationErrorCode.UNSUPPORTED_CITATIONS,
                        "Unsupported finding contains citations.",
                        dimension,
                        document_id,
                    )

                seen: set[int] = set()

                for source_id in source_ids:
                    if not self.valid_source_id(source_id):
                        reject(
                            ComparisonCitationErrorCode.INVALID_SOURCE_ID,
                            "Finding contains an invalid source ID.",
                            dimension,
                            document_id,
                        )
                        continue

                    if source_id in seen:
                        reject(
                            ComparisonCitationErrorCode.DUPLICATE_CITATIONS,
                            "Finding contains duplicate citations.",
                            dimension,
                            document_id,
                            source_id,
                        )
                        continue

                    seen.add(source_id)

                    source = registry.get(source_id)

                    if source is None:
                        reject(
                            ComparisonCitationErrorCode.UNKNOWN_SOURCE,
                            "Finding cites unavailable evidence.",
                            dimension,
                            document_id,
                            source_id,
                        )
                        continue

                    if source.document_id != document_id:
                        reject(
                            ComparisonCitationErrorCode.CROSS_PAPER_CITATION,
                            "Finding cites evidence from another paper.",
                            dimension,
                            document_id,
                            source_id,
                        )
                        continue

                    if supported:
                        finding_evidence.add(source_id)
                        cited_ids.add(source_id)

                        diagnostics.append(
                            DimensionAlignmentDiagnostic(
                                dimension=dimension,
                                document_id=document_id,
                                source_id=source_id,
                                retrieved_dimensions=tuple(
                                    mappings[source_id].dimensions
                                ),
                            )
                        )

            synthesis_papers: set[str] = set()
            synthesis_seen: set[int] = set()

            for source_id in comparison.source_ids:
                if not self.valid_source_id(source_id):
                    reject(
                        ComparisonCitationErrorCode.INVALID_SOURCE_ID,
                        "Synthesis contains an invalid source ID.",
                        dimension,
                    )
                    continue

                if source_id in synthesis_seen:
                    reject(
                        ComparisonCitationErrorCode.DUPLICATE_CITATIONS,
                        "Synthesis contains duplicate citations.",
                        dimension,
                        source_id=source_id,
                    )
                    continue

                synthesis_seen.add(source_id)

                if source_id not in registry:
                    reject(
                        ComparisonCitationErrorCode.UNKNOWN_SOURCE,
                        "Synthesis cites unavailable evidence.",
                        dimension,
                        source_id=source_id,
                    )
                    continue

                if source_id not in finding_evidence:
                    reject(
                        ComparisonCitationErrorCode.INVALID_SYNTHESIS,
                        "Synthesis cites evidence outside supported findings.",
                        dimension,
                        source_id=source_id,
                    )
                    continue

                synthesis_papers.add(registry[source_id].document_id)

                cited_ids.add(source_id)

            if comparison.comparability == ComparabilityStatus.COMPARABLE:
                expected_papers = set(request.document_ids)

                if (
                    supported_papers != expected_papers
                    or synthesis_papers != expected_papers
                ):
                    reject(
                        ComparisonCitationErrorCode.INVALID_SYNTHESIS,
                        "Comparable synthesis must cite every selected paper.",
                        dimension,
                    )

            elif comparison.comparability == ComparabilityStatus.PARTIALLY_COMPARABLE:
                if len(supported_papers) < 2 or len(synthesis_papers) < 2:
                    reject(
                        ComparisonCitationErrorCode.INVALID_SYNTHESIS,
                        "Partial comparison requires evidence from two papers.",
                        dimension,
                    )

            elif (
                comparison.comparability == ComparabilityStatus.INSUFFICIENT_EVIDENCE
                and comparison.source_ids
            ):
                reject(
                    ComparisonCitationErrorCode.INVALID_SYNTHESIS,
                    "Insufficient comparison contains synthesis citations.",
                    dimension,
                )

        return ComparisonCitationValidationResult(
            issues=tuple(issues),
            cited_source_ids=(tuple(sorted(cited_ids)) if not issues else ()),
            diagnostics=tuple(diagnostics),
        )
