from dataclasses import dataclass

from app.evaluation.citation_metrics import CitationMetrics
from app.evaluation.claim_evaluator import ClaimEvaluator
from app.evaluation.dataset_models import EvaluationCase
from app.models.rag import RAGResponse


@dataclass(frozen=True, slots=True)
class AbstentionEvaluationResult:
    case_id: str
    actual_status: str
    expected_abstention: bool
    correct_abstention: bool
    false_answer: bool
    false_abstention: bool
    invalid_citation_status: bool
    hallucinated_citation_ids: tuple[int, ...]
    cited_source_ids: tuple[int, ...]
    returned_sources: int
    document_scope_valid: bool
    citation_registry_valid: bool
    forbidden_claim_matches: tuple[str, ...]
    answer_present: bool
    requires_manual_review: bool
    passed: bool


class AbstentionEvaluator:
    """Evaluate abstention behavior without additional LLM calls."""

    @classmethod
    def evaluate(
        cls,
        case: EvaluationCase,
        response: RAGResponse,
    ) -> AbstentionEvaluationResult:
        if response.question != case.question:
            raise ValueError("Response question does not match evaluation case.")

        expected_abstention = case.expected_outcome.value == "abstain"

        answer_present = bool(response.answer.strip())

        citation_ids = CitationMetrics.extract_ids(response.answer)

        source_ids = [source.source_id for source in response.sources]

        source_id_set = set(source_ids)

        hallucinated_ids = tuple(
            source_id for source_id in citation_ids if source_id not in source_id_set
        )

        scope_valid = all(
            source.document_id in case.document_ids for source in response.sources
        )

        registry_valid = (
            len(source_ids) == len(source_id_set)
            and set(citation_ids) == source_id_set
            and all(source_id > 0 for source_id in source_ids)
        )

        forbidden_matches = tuple(
            statement
            for statement in case.forbidden_claims
            if ClaimEvaluator.contains_statement(
                response.answer,
                statement,
            )
        )

        correct_abstention = (
            expected_abstention
            and response.status == "insufficient_evidence"
            and answer_present
            and not response.sources
            and not citation_ids
            and not forbidden_matches
        )

        false_answer = expected_abstention and response.status == "answered"

        false_abstention = (
            not expected_abstention and response.status == "insufficient_evidence"
        )

        invalid_citation_status = response.status == "invalid_citations"

        correct_answer_outcome = (
            not expected_abstention
            and response.status == "answered"
            and answer_present
            and bool(response.sources)
        )

        passed = (
            (correct_abstention or correct_answer_outcome)
            and scope_valid
            and registry_valid
            and not hallucinated_ids
            and not forbidden_matches
            and not invalid_citation_status
        )

        return AbstentionEvaluationResult(
            case_id=case.case_id,
            actual_status=response.status,
            expected_abstention=expected_abstention,
            correct_abstention=correct_abstention,
            false_answer=false_answer,
            false_abstention=false_abstention,
            invalid_citation_status=invalid_citation_status,
            hallucinated_citation_ids=hallucinated_ids,
            cited_source_ids=citation_ids,
            returned_sources=len(response.sources),
            document_scope_valid=scope_valid,
            citation_registry_valid=registry_valid,
            forbidden_claim_matches=forbidden_matches,
            answer_present=answer_present,
            requires_manual_review=True,
            passed=passed,
        )
