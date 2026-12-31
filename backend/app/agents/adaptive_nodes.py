from time import perf_counter
from typing import Literal

from app.agents.evidence_assessor import ResearchEvidenceAssessor
from app.agents.intent_classifier import ResearchIntentClassifier
from app.agents.nodes import ResearchAgentNodes
from app.agents.retry_policy import ResearchRetryPolicy
from app.agents.state import AgentState
from app.agents.tools import ResearchToolExecutor
from app.models.agent import (
    AgentEvidenceStatus,
    AgentExecutionStatus,
)


class AdaptiveResearchNodes(ResearchAgentNodes):
    """Evidence-aware execution nodes for the research agent."""

    def __init__(
        self,
        classifier: ResearchIntentClassifier | None = None,
        executor: ResearchToolExecutor | None = None,
        assessor: ResearchEvidenceAssessor | None = None,
        retry_policy: ResearchRetryPolicy | None = None,
    ):
        super().__init__(
            classifier=classifier,
            executor=executor,
        )

        self.assessor = (
            assessor
            if assessor is not None
            else ResearchEvidenceAssessor()
        )

        self.retry_policy = (
            retry_policy
            if retry_policy is not None
            else ResearchRetryPolicy()
        )

    @staticmethod
    def effective_top_k(state: AgentState) -> int:
        return ResearchRetryPolicy.top_k_for_attempt(
            state["request"].top_k,
            state["attempts"],
        )

    def assess_evidence(self, state: AgentState) -> dict:
        started = perf_counter()

        assessment = self.assessor.assess(state)

        elapsed = (perf_counter() - started) * 1000

        return {
            "evidence_status": assessment.status,
            "trace": self.append_trace(
                state,
                node="assess_evidence",
                action=assessment.reason,
                duration_ms=elapsed,
            ),
        }

    def route_after_assessment(
        self,
        state: AgentState,
    ) -> Literal["correct_retrieval", "finalize"]:
        decision = self.retry_policy.decide(state)

        if decision.should_retry:
            return "correct_retrieval"

        return "finalize"

    def correct_retrieval(
        self,
        state: AgentState,
    ) -> dict:
        started = perf_counter()

        decision = self.retry_policy.decide(state)

        if not decision.should_retry:
            raise RuntimeError(
                "Corrective retrieval is not permitted."
            )

        elapsed = (perf_counter() - started) * 1000

        return {
            "text_response": None,
            "multimodal_response": None,
            "evidence_status": AgentEvidenceStatus.NOT_ASSESSED,
            "execution_status": AgentExecutionStatus.RUNNING,
            "trace": self.append_trace(
                state,
                node="correct_retrieval",
                action=decision.reason,
                duration_ms=elapsed,
            ),
        }

    def finalize(self, state: AgentState) -> dict:
        started = perf_counter()

        evidence = state["evidence_status"]

        updates = {}

        if evidence == AgentEvidenceStatus.SUFFICIENT:
            status = AgentExecutionStatus.ANSWERED
            reason = "Research answer accepted."
            error = None

        elif evidence == AgentEvidenceStatus.INSUFFICIENT:
            status = AgentExecutionStatus.INSUFFICIENT_EVIDENCE

            decision = self.retry_policy.decide(state)

            reason = (
                f"Research answer unavailable. "
                f"{decision.reason}"
            )

            error = None

            updates["text_response"] = None
            updates["multimodal_response"] = None

        elif evidence == AgentEvidenceStatus.INVALID:
            status = AgentExecutionStatus.FAILED
            reason = "Research response failed evidence validation."
            error = reason

            updates["text_response"] = None
            updates["multimodal_response"] = None

        else:
            raise RuntimeError(
                "Cannot finalize unassessed research evidence."
            )

        elapsed = (perf_counter() - started) * 1000

        updates.update(
            {
                "execution_status": status,
                "error": error,
                "trace": self.append_trace(
                    state,
                    node="finalize",
                    action=reason,
                    duration_ms=elapsed,
                ),
            }
        )

        return updates
