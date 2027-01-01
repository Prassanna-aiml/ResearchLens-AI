from collections.abc import Sequence
from dataclasses import dataclass

from app.evaluation.dataset_models import EvaluationCase
from app.evaluation.retrieval_metrics import (
    RetrievalMetricResult,
    RetrievalMetrics,
)
from app.evaluation.visual_evidence_matcher import (
    VisualEvidenceMatch,
    VisualEvidenceMatcher,
)
from app.models.visual import VisualAsset


@dataclass(frozen=True, slots=True)
class VisualRetrievalEvaluation:
    case_id: str
    matches: tuple[VisualEvidenceMatch, ...]
    metrics: tuple[RetrievalMetricResult, ...]


class VisualRetrievalEvaluator:
    @staticmethod
    def evaluate(
        case: EvaluationCase,
        assets: Sequence[VisualAsset],
        cutoffs: Sequence[int] = (1, 3, 5),
    ) -> VisualRetrievalEvaluation:
        if case.expected_outcome.value != "answer":
            raise ValueError("Expected an answerable case.")

        if not cutoffs:
            raise ValueError("At least one cutoff is required.")

        for k in cutoffs:
            RetrievalMetrics.validate_k(k)

        if len(cutoffs) != len(set(cutoffs)):
            raise ValueError("Duplicate cutoffs.")

        evidence = [
            item for item in case.evidence if item.modality.value in {"figure", "table"}
        ]

        if len(evidence) != 1:
            raise ValueError("Exactly one visual evidence entry is required.")

        relevance = {item.evidence_id: item.relevance_grade for item in evidence}

        matches = VisualEvidenceMatcher.match_ranked(
            assets,
            evidence,
        )

        ranked_ids = tuple(
            match.matched_evidence_ids[0]
            if match.is_relevant
            else f"unmatched:{match.rank}"
            for match in matches
        )

        metrics = tuple(
            RetrievalMetrics.evaluate(
                ranked_ids,
                relevance,
                k,
            )
            for k in cutoffs
        )

        return VisualRetrievalEvaluation(
            case_id=case.case_id,
            matches=matches,
            metrics=metrics,
        )
