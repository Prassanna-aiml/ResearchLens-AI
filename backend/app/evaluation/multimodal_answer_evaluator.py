from dataclasses import dataclass

from app.evaluation.citation_metrics import CitationMetrics
from app.evaluation.dataset_models import EvaluationCase
from app.evaluation.visual_evidence_matcher import VisualEvidenceMatcher
from app.models.multimodal_response import MultimodalRAGResponse


@dataclass(frozen=True, slots=True)
class MultimodalAnswerMetrics:
    case_id: str
    answered: bool
    generation_performed: bool
    citation_validity: bool
    document_scope_valid: bool
    visual_citation_present: bool
    visual_evidence_recovered: bool
    visual_evidence_recall: float
    visual_reference_precision: float
    cited_visual_sources: int
    matching_visual_sources: int
    expected_visual_evidence: int
    recovered_evidence_ids: tuple[str, ...]
    passed: bool


class MultimodalAnswerEvaluator:
    @staticmethod
    def evaluate(
        case: EvaluationCase,
        response: MultimodalRAGResponse,
    ) -> MultimodalAnswerMetrics:
        if case.expected_outcome.value != "answer":
            raise ValueError("Expected an answerable case.")

        if response.question != case.question:
            raise ValueError("Question mismatch.")

        evidence = [
            item for item in case.evidence if item.modality.value in {"figure", "table"}
        ]

        if not evidence:
            raise ValueError("Visual evidence is required.")

        source_ids = [source.source_id for source in response.sources]

        cited_ids = response.cited_source_ids

        citation_validity = (
            bool(cited_ids)
            and len(source_ids) == len(set(source_ids))
            and len(cited_ids) == len(set(cited_ids))
            and set(cited_ids) == set(source_ids)
            and set(cited_ids) == set(CitationMetrics.extract_ids(response.answer))
            and all(source_id > 0 for source_id in cited_ids)
        )

        document_scope_valid = all(
            (
                source.asset.document_id
                if source.modality == "visual"
                else source.document_id
            )
            in case.document_ids
            for source in response.sources
        )

        visual_sources = [
            source
            for source in response.sources
            if source.modality == "visual" and source.source_id in cited_ids
        ]

        recovered_ids = set()
        matching_sources = 0

        for source in visual_sources:
            matched_ids = {
                item.evidence_id
                for item in evidence
                if VisualEvidenceMatcher.matches(source.asset, item)
            }

            if matched_ids:
                matching_sources += 1
                recovered_ids.update(matched_ids)

        recall = len(recovered_ids) / len(evidence)

        precision = matching_sources / len(visual_sources) if visual_sources else 0.0

        answered = response.status == "answered"

        passed = (
            answered
            and bool(response.answer.strip())
            and response.generation_performed
            and citation_validity
            and document_scope_valid
            and bool(visual_sources)
            and recall == 1.0
        )

        return MultimodalAnswerMetrics(
            case_id=case.case_id,
            answered=answered,
            generation_performed=response.generation_performed,
            citation_validity=citation_validity,
            document_scope_valid=document_scope_valid,
            visual_citation_present=bool(visual_sources),
            visual_evidence_recovered=bool(recovered_ids),
            visual_evidence_recall=recall,
            visual_reference_precision=precision,
            cited_visual_sources=len(visual_sources),
            matching_visual_sources=matching_sources,
            expected_visual_evidence=len(evidence),
            recovered_evidence_ids=tuple(sorted(recovered_ids)),
            passed=passed,
        )
