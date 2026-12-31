from dataclasses import dataclass

from app.agents.state import AgentState
from app.agents.visual_retry import VisualRetrySchedule
from app.models.agent import (
    AgentEvidenceStatus,
    AgentIntent,
    AgentTool,
)


@dataclass(frozen=True)
class RetryDecision:
    should_retry: bool
    reason: str


class ResearchRetryPolicy:
    MAX_TOP_K = 20

    @classmethod
    def top_k_for_attempt(
        cls,
        initial_top_k: int,
        completed_attempts: int,
    ) -> int:
        return min(
            initial_top_k * (2 ** completed_attempts),
            cls.MAX_TOP_K,
        )

    def decide(
        self,
        state: AgentState,
    ) -> RetryDecision:
        if (
            state["evidence_status"]
            != AgentEvidenceStatus.INSUFFICIENT
        ):
            return RetryDecision(
                False,
                "Evidence status does not permit a retry.",
            )

        request = state["request"]
        routing = state["routing"]
        attempts = state["attempts"]

        if routing is None or attempts < 1:
            return RetryDecision(
                False,
                "No completed research attempt is available.",
            )

        if attempts >= request.max_attempts:
            return RetryDecision(
                False,
                "Maximum research attempts reached.",
            )

        if (
            routing.intent == AgentIntent.VISUAL_RESEARCH
            and not request.allow_visuals
        ):
            return RetryDecision(
                False,
                "Required visual retrieval is disabled.",
            )

        previous_top_k = self.top_k_for_attempt(
            request.top_k,
            attempts - 1,
        )

        next_top_k = self.top_k_for_attempt(
            request.top_k,
            attempts,
        )

        changes = []

        if next_top_k > previous_top_k:
            changes.append(
                f"Expand text retrieval from "
                f"{previous_top_k} to {next_top_k} chunks."
            )

        if routing.tool == AgentTool.MULTIMODAL_RAG:
            previous_strategy = (
                VisualRetrySchedule.strategy_for_attempt(
                    attempts - 1
                )
            )

            next_strategy = (
                VisualRetrySchedule.strategy_for_attempt(
                    attempts
                )
            )

            if previous_strategy != next_strategy:
                changes.append(
                    f"Change visual retrieval from "
                    f"{previous_strategy} to {next_strategy}."
                )

        if not changes:
            return RetryDecision(
                False,
                "No further retrieval expansion is possible.",
            )

        return RetryDecision(
            True,
            " ".join(changes),
        )
