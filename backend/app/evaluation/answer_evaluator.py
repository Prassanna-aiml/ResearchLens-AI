from dataclasses import dataclass

from app.evaluation.answer_metrics import (
    AnswerMetricResult,
    AnswerMetrics,
)
from app.evaluation.claim_evaluator import (
    ClaimEvaluationResult,
    ClaimEvaluator,
)
from app.evaluation.dataset_models import EvaluationCase


@dataclass(frozen=True, slots=True)
class AnswerEvaluationResult:
    case_id: str
    expected_outcome: str
    actual_status: str
    outcome_correct: bool
    answer_metrics: AnswerMetricResult | None
    claim_metrics: ClaimEvaluationResult | None
    requires_manual_review: bool


class AnswerEvaluator:
    VALID_STATUSES = frozenset(
        {
            "answered",
            "partial",
            "insufficient_evidence",
            "invalid_citations",
            "failed",
        }
    )

    @classmethod
    def evaluate(
        cls,
        case: EvaluationCase,
        answer: str,
        status: str,
    ) -> AnswerEvaluationResult:
        if status not in cls.VALID_STATUSES:
            raise ValueError("Unsupported answer status.")

        expected = case.expected_outcome.value

        outcome_correct = (
            expected == "answer" and status == "answered" and bool(answer.strip())
        ) or (expected == "abstain" and status == "insufficient_evidence")

        answer_metrics = None
        claim_metrics = None

        if expected == "answer":
            if not case.reference_answer:
                raise ValueError("Reference answer is required.")

            answer_metrics = AnswerMetrics.evaluate(
                answer,
                case.reference_answer,
            )

            claim_metrics = ClaimEvaluator.evaluate(
                answer,
                case.expected_claims,
                case.forbidden_claims,
            )

        return AnswerEvaluationResult(
            case_id=case.case_id,
            expected_outcome=expected,
            actual_status=status,
            outcome_correct=outcome_correct,
            answer_metrics=answer_metrics,
            claim_metrics=claim_metrics,
            requires_manual_review=True,
        )
