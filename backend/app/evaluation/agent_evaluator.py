from dataclasses import dataclass

from app.evaluation.citation_metrics import CitationMetrics
from app.evaluation.dataset_models import EvaluationCase
from app.evaluation.evidence_matcher import TextEvidenceMatcher
from app.evaluation.visual_evidence_matcher import VisualEvidenceMatcher
from app.models.agent_response import AgentResponse


@dataclass(frozen=True, slots=True)
class AgentEvaluationMetrics:
    case_id: str
    routing_correct: bool
    expected_tool: str
    actual_tool: str
    answered: bool
    outcome_correct: bool
    attempt_budget_valid: bool
    attempts: int
    retries: int
    trace_valid: bool
    citation_validity: bool
    document_scope_valid: bool
    evidence_recall: float
    recovered_evidence_ids: tuple[str, ...]
    total_time_ms: float
    passed: bool


class AgentEvaluator:
    @staticmethod
    def evaluate(
        case: EvaluationCase,
        response: AgentResponse,
    ) -> AgentEvaluationMetrics:
        if case.expected_tool is None:
            raise ValueError("Expected tool is required.")

        if response.question != case.question:
            raise ValueError("Question mismatch.")

        expected_tool = str(case.expected_tool)
        actual_tool = response.tool.value

        routing_correct = actual_tool == expected_tool
        answered = response.status.value == "answered"

        outcome_correct = (
            answered
            if case.expected_outcome.value == "answer"
            else response.status.value == "insufficient_evidence"
        )

        attempt_budget_valid = 1 <= response.attempts <= response.max_attempts <= 3

        sequences = [event.sequence for event in response.trace]

        attempts = [event.attempt for event in response.trace]

        execute_node = (
            "execute_text" if actual_tool == "text_rag" else "execute_multimodal"
        )

        expected_nodes = ["classify"]
        expected_attempts = [0]

        for attempt in range(1, response.attempts + 1):
            expected_nodes.extend(
                [
                    execute_node,
                    "assess_evidence",
                ]
            )
            expected_attempts.extend([attempt, attempt])

            if attempt < response.attempts:
                expected_nodes.append("correct_retrieval")
                expected_attempts.append(attempt)

        expected_nodes.append("finalize")
        expected_attempts.append(response.attempts)

        trace_valid = (
            attempt_budget_valid
            and bool(response.trace)
            and sequences == list(range(1, len(response.trace) + 1))
            and attempts == expected_attempts
            and [event.node for event in response.trace] == expected_nodes
        )

        source_ids = [source.source_id for source in response.sources]

        inline_ids = CitationMetrics.extract_ids(response.answer)

        citation_validity = (
            len(source_ids) == len(set(source_ids))
            and source_ids == response.cited_source_ids
            and set(source_ids) == set(inline_ids)
            and all(source_id > 0 for source_id in source_ids)
            and bool(source_ids) == answered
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

        recovered = set()

        for source in response.sources:
            if source.source_id not in inline_ids:
                continue

            for evidence in case.evidence:
                if source.modality == "visual":
                    matched = VisualEvidenceMatcher.matches(source.asset, evidence)
                else:
                    matched = (
                        evidence.modality.value == "text"
                        and source.document_id == evidence.document_id
                        and source.page_number == evidence.page_number
                        and bool(TextEvidenceMatcher.normalize(evidence.reference_text))
                        and TextEvidenceMatcher.normalize(evidence.reference_text)
                        in TextEvidenceMatcher.normalize(source.text)
                    )

                if matched:
                    recovered.add(evidence.evidence_id)

        evidence_recall = len(recovered) / len(case.evidence) if case.evidence else 0.0

        evidence_valid = (
            evidence_recall == 1.0
            if case.expected_outcome.value == "answer"
            else not response.sources
        )

        passed = all(
            (
                routing_correct,
                outcome_correct,
                attempt_budget_valid,
                trace_valid,
                citation_validity,
                document_scope_valid,
                evidence_valid,
            )
        )

        return AgentEvaluationMetrics(
            case_id=case.case_id,
            routing_correct=routing_correct,
            expected_tool=expected_tool,
            actual_tool=actual_tool,
            answered=answered,
            outcome_correct=outcome_correct,
            attempt_budget_valid=attempt_budget_valid,
            attempts=response.attempts,
            retries=response.attempts - 1,
            trace_valid=trace_valid,
            citation_validity=citation_validity,
            document_scope_valid=document_scope_valid,
            evidence_recall=evidence_recall,
            recovered_evidence_ids=tuple(sorted(recovered)),
            total_time_ms=response.total_time_ms,
            passed=passed,
        )
