from dataclasses import dataclass

from app.evaluation.dataset_models import EvaluationCase
from app.evaluation.evidence_matcher import TextEvidenceMatcher
from app.models.comparison import ComparisonResponse


@dataclass(frozen=True, slots=True)
class ComparisonEvaluationResult:
    case_id: str
    status: str
    question_valid: bool
    document_scope_valid: bool
    dimension_coverage: float
    paper_coverage: float
    supported_finding_coverage: float
    citation_ownership_valid: bool
    citation_registry_valid: bool
    evidence_recall: float
    matched_evidence_ids: tuple[str, ...]
    expected_evidence_count: int
    comparability_labels: tuple[str, ...]
    limitations_present: bool
    generation_performed: bool
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    requires_scientific_review: bool
    passed: bool


class ComparisonEvaluator:
    """Evaluate structured multi-paper research responses."""

    @classmethod
    def evaluate(
        cls,
        case: EvaluationCase,
        response: ComparisonResponse,
    ) -> ComparisonEvaluationResult:
        if case.task.value != "comparison":
            raise ValueError("Expected a comparison case.")

        if not case.evidence:
            raise ValueError("Comparison evidence is required.")

        expected_papers = set(case.document_ids)

        expected_dimensions = {
            getattr(dimension, "value", dimension)
            for dimension in case.comparison_dimensions
        }

        if not expected_dimensions:
            raise ValueError("Comparison dimensions are required.")

        question_valid = response.question == case.question

        actual_papers = {paper.document_id for paper in response.papers}

        source_map = {source.source_id: source for source in response.sources}

        document_scope_valid = actual_papers == expected_papers and all(
            source.document_id in expected_papers for source in response.sources
        )

        actual_dimensions = {
            comparison.dimension.value for comparison in response.comparisons
        }

        dimension_coverage = len(expected_dimensions & actual_dimensions) / len(
            expected_dimensions
        )

        requested_dimensions_valid = {
            dimension.value for dimension in response.dimensions
        } == expected_dimensions

        supported_pairs = set()
        cited_papers = set()
        cited_ids = set()
        matched_evidence = set()

        ownership_valid = True

        for comparison in response.comparisons:
            dimension = comparison.dimension.value

            for finding in comparison.findings:
                if finding.status.value == "supported":
                    supported_pairs.add((finding.document_id, dimension))

                for source_id in finding.source_ids:
                    cited_ids.add(source_id)
                    source = source_map.get(source_id)

                    if source is None or source.document_id != finding.document_id:
                        ownership_valid = False
                        continue

                    if finding.status.value != "supported":
                        ownership_valid = False
                        continue

                    cited_papers.add(source.document_id)

                    for evidence in case.evidence:
                        if (
                            evidence.modality.value == "text"
                            and evidence.document_id == source.document_id
                            and evidence.page_number == source.page_number
                            and TextEvidenceMatcher.normalize(evidence.reference_text)
                            in TextEvidenceMatcher.normalize(source.text)
                        ):
                            matched_evidence.add(evidence.evidence_id)

            cited_ids.update(comparison.source_ids)

        registry_valid = len(source_map) == len(response.sources) and cited_ids == set(
            source_map
        )

        expected_pairs = {
            (document_id, dimension)
            for document_id in expected_papers
            for dimension in expected_dimensions
        }

        paper_coverage = len(cited_papers & expected_papers) / len(expected_papers)

        finding_coverage = len(supported_pairs & expected_pairs) / len(expected_pairs)

        evidence_recall = len(matched_evidence) / len(case.evidence)

        comparability_labels = tuple(
            comparison.comparability.value for comparison in response.comparisons
        )

        limitations_present = any(
            limitation.strip() for limitation in response.limitations
        ) or any(
            limitation.strip()
            for comparison in response.comparisons
            for limitation in comparison.limitations
        )

        restrictions_valid = all(
            comparison.comparability.value == "comparable"
            or any(limitation.strip() for limitation in comparison.limitations)
            for comparison in response.comparisons
        )

        passed = (
            response.status.value in {"answered", "partial"}
            and question_valid
            and document_scope_valid
            and requested_dimensions_valid
            and actual_dimensions == expected_dimensions
            and dimension_coverage == 1.0
            and paper_coverage == 1.0
            and finding_coverage == 1.0
            and ownership_valid
            and registry_valid
            and evidence_recall == 1.0
            and restrictions_valid
            and response.generation_performed
        )

        return ComparisonEvaluationResult(
            case_id=case.case_id,
            status=response.status.value,
            question_valid=question_valid,
            document_scope_valid=document_scope_valid,
            dimension_coverage=dimension_coverage,
            paper_coverage=paper_coverage,
            supported_finding_coverage=finding_coverage,
            citation_ownership_valid=ownership_valid,
            citation_registry_valid=registry_valid,
            evidence_recall=evidence_recall,
            matched_evidence_ids=tuple(sorted(matched_evidence)),
            expected_evidence_count=len(case.evidence),
            comparability_labels=comparability_labels,
            limitations_present=limitations_present,
            generation_performed=response.generation_performed,
            retrieval_time_ms=response.retrieval_time_ms,
            generation_time_ms=response.generation_time_ms,
            total_time_ms=response.total_time_ms,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            total_tokens=response.usage.total_tokens,
            requires_scientific_review=True,
            passed=passed,
        )
