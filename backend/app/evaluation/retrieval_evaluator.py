from collections.abc import Sequence
from dataclasses import dataclass

from app.evaluation.dataset_models import EvaluationCase
from app.evaluation.evidence_matcher import (
    EvidenceMatch,
    TextEvidenceMatcher,
)
from app.evaluation.retrieval_metrics import (
    RetrievalMetricResult,
    RetrievalMetrics,
)
from app.models.retrieval import RetrievedChunk


@dataclass(frozen=True, slots=True)
class TextRetrievalEvaluation:
    case_id: str
    matches: tuple[EvidenceMatch, ...]
    ranked_evidence_ids: tuple[str, ...]
    metrics: tuple[RetrievalMetricResult, ...]


class TextRetrievalEvaluator:
    @staticmethod
    def evaluate(
        case: EvaluationCase,
        chunks: Sequence[RetrievedChunk],
        cutoffs: Sequence[int] = (1, 3, 5, 10),
    ) -> TextRetrievalEvaluation:
        if case.expected_outcome.value != "answer":
            raise ValueError("Expected an answerable evaluation case.")

        if not cutoffs:
            raise ValueError("At least one cutoff is required.")

        for k in cutoffs:
            RetrievalMetrics.validate_k(k)

        if len(cutoffs) != len(set(cutoffs)):
            raise ValueError("Duplicate cutoffs are not allowed.")

        evidence = [item for item in case.evidence if item.modality.value == "text"]

        if not evidence:
            raise ValueError("Text evidence is required.")

        relevance = {item.evidence_id: item.relevance_grade for item in evidence}

        if len(evidence) != 1:
            raise ValueError(
                "This evaluator currently requires exactly "
                "one text evidence entry per question."
            )

        matches = TextEvidenceMatcher.match_ranked(
            chunks,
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

        return TextRetrievalEvaluation(
            case_id=case.case_id,
            matches=tuple(matches),
            ranked_evidence_ids=ranked_ids,
            metrics=metrics,
        )
