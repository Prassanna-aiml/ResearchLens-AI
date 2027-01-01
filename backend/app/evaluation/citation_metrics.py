import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.evaluation.dataset_models import GroundTruthEvidence
from app.evaluation.evidence_matcher import TextEvidenceMatcher
from app.models.rag import RAGSource


@dataclass(frozen=True, slots=True)
class CitationMetricResult:
    cited_ids: tuple[int, ...]
    available_source_ids: tuple[int, ...]
    valid_ids: tuple[int, ...]
    invalid_ids: tuple[int, ...]
    uncited_source_ids: tuple[int, ...]
    matching_source_ids: tuple[int, ...]
    matched_evidence_ids: tuple[str, ...]
    total_citations: int
    citation_validity: float
    reference_match_precision: float
    evidence_recall: float
    requires_entailment_review: bool


class CitationMetrics:
    @staticmethod
    def extract_ids(answer: str) -> tuple[int, ...]:
        return tuple(
            dict.fromkeys(
                int(value)
                for value in re.findall(
                    r"\[([1-9][0-9]{0,8})\]",
                    answer,
                )
            )
        )

    @staticmethod
    def matches_evidence(
        source: RAGSource,
        evidence: GroundTruthEvidence,
    ) -> bool:
        if evidence.modality.value != "text":
            return False

        if source.document_id != evidence.document_id:
            return False

        if source.page_number != evidence.page_number:
            return False

        reference = TextEvidenceMatcher.normalize(evidence.reference_text)

        return bool(
            reference and reference in TextEvidenceMatcher.normalize(source.text)
        )

    @classmethod
    def evaluate(
        cls,
        answer: str,
        sources: Sequence[RAGSource],
        evidence: Sequence[GroundTruthEvidence],
    ) -> CitationMetricResult:
        source_map = {source.source_id: source for source in sources}

        if len(source_map) != len(sources):
            raise ValueError("Duplicate source IDs.")

        text_evidence = [item for item in evidence if item.modality.value == "text"]

        evidence_ids = {item.evidence_id for item in text_evidence}

        if len(evidence_ids) != len(text_evidence):
            raise ValueError("Duplicate evidence IDs.")

        cited_ids = cls.extract_ids(answer)

        valid_ids = tuple(
            source_id for source_id in cited_ids if source_id in source_map
        )

        invalid_ids = tuple(
            source_id for source_id in cited_ids if source_id not in source_map
        )

        uncited_ids = tuple(sorted(set(source_map) - set(cited_ids)))

        matching_ids = []
        matched_evidence = set()

        for source_id in valid_ids:
            source = source_map[source_id]

            matched = {
                item.evidence_id
                for item in text_evidence
                if cls.matches_evidence(source, item)
            }

            if matched:
                matching_ids.append(source_id)
                matched_evidence.update(matched)

        return CitationMetricResult(
            cited_ids=cited_ids,
            available_source_ids=tuple(sorted(source_map)),
            valid_ids=valid_ids,
            invalid_ids=invalid_ids,
            uncited_source_ids=uncited_ids,
            matching_source_ids=tuple(matching_ids),
            matched_evidence_ids=tuple(sorted(matched_evidence)),
            total_citations=len(cited_ids),
            citation_validity=(len(valid_ids) / len(cited_ids) if cited_ids else 0.0),
            reference_match_precision=(
                len(matching_ids) / len(cited_ids) if cited_ids else 0.0
            ),
            evidence_recall=(
                len(matched_evidence) / len(evidence_ids) if evidence_ids else 0.0
            ),
            requires_entailment_review=True,
        )
