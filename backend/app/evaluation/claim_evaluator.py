from collections.abc import Sequence
from dataclasses import dataclass

from app.evaluation.answer_metrics import AnswerMetrics
from app.evaluation.dataset_models import ExpectedClaim


@dataclass(frozen=True, slots=True)
class ClaimMatch:
    claim_id: str
    statement: str
    required: bool
    matched: bool


@dataclass(frozen=True, slots=True)
class ClaimEvaluationResult:
    total_claims: int
    matched_claims: int
    required_claims: int
    matched_required_claims: int
    claim_coverage: float
    required_claim_coverage: float
    forbidden_claim_matches: tuple[str, ...]
    claims: tuple[ClaimMatch, ...]


class ClaimEvaluator:
    @staticmethod
    def contains_statement(
        answer: str,
        statement: str,
    ) -> bool:
        answer_tokens = AnswerMetrics.tokenize(answer)
        statement_tokens = AnswerMetrics.tokenize(statement)

        if not statement_tokens:
            return False

        size = len(statement_tokens)

        return any(
            answer_tokens[index : index + size] == statement_tokens
            for index in range(len(answer_tokens) - size + 1)
        )

    @classmethod
    def evaluate(
        cls,
        answer: str,
        expected_claims: Sequence[ExpectedClaim],
        forbidden_claims: Sequence[str] = (),
    ) -> ClaimEvaluationResult:
        claims = tuple(
            ClaimMatch(
                claim_id=claim.claim_id,
                statement=claim.statement,
                required=claim.required,
                matched=cls.contains_statement(
                    answer,
                    claim.statement,
                ),
            )
            for claim in expected_claims
        )

        matched = sum(claim.matched for claim in claims)

        required = sum(claim.required for claim in claims)

        matched_required = sum(claim.required and claim.matched for claim in claims)

        forbidden_matches = tuple(
            statement
            for statement in forbidden_claims
            if cls.contains_statement(answer, statement)
        )

        return ClaimEvaluationResult(
            total_claims=len(claims),
            matched_claims=matched,
            required_claims=required,
            matched_required_claims=matched_required,
            claim_coverage=(matched / len(claims) if claims else 0.0),
            required_claim_coverage=(matched_required / required if required else 0.0),
            forbidden_claim_matches=forbidden_matches,
            claims=claims,
        )
