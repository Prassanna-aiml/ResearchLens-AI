from time import perf_counter
from typing import Literal

from app.agents.intent_classifier import ResearchIntentClassifier
from app.agents.state import AgentState
from app.agents.tools import ResearchToolExecutor
from app.agents.visual_retry import VisualRetrySchedule
from app.models.agent import (
    AgentEvidenceStatus,
    AgentExecutionStatus,
    AgentTool,
    AgentTraceEvent,
)


class ResearchAgentNodes:
    """Execution nodes for the research agent."""

    def __init__(
        self,
        classifier: ResearchIntentClassifier | None = None,
        executor: ResearchToolExecutor | None = None,
    ):
        self.classifier = (
            classifier
            if classifier is not None
            else ResearchIntentClassifier()
        )

        self.executor = (
            executor
            if executor is not None
            else ResearchToolExecutor()
        )

    @staticmethod
    def append_trace(
        state: AgentState,
        node: str,
        action: str,
        duration_ms: float = 0.0,
        attempt: int | None = None,
    ) -> list[AgentTraceEvent]:
        event = AgentTraceEvent(
            sequence=len(state["trace"]) + 1,
            node=node,
            action=action,
            duration_ms=duration_ms,
            attempt=(
                state["attempts"]
                if attempt is None
                else attempt
            ),
        )

        return [*state["trace"], event]

    def classify(self, state: AgentState) -> dict:
        started = perf_counter()

        decision = self.classifier.classify(
            state["request"]
        )

        elapsed = (perf_counter() - started) * 1000

        return {
            "routing": decision,
            "execution_status": AgentExecutionStatus.RUNNING,
            "trace": self.append_trace(
                state,
                node="classify",
                action=decision.reason,
                duration_ms=elapsed,
            ),
        }

    @staticmethod
    def route(
        state: AgentState,
    ) -> Literal["execute_text", "execute_multimodal"]:
        decision = state["routing"]

        if decision is None:
            raise RuntimeError(
                "Research routing decision is unavailable."
            )

        if decision.tool == AgentTool.TEXT_RAG:
            return "execute_text"

        if decision.tool == AgentTool.MULTIMODAL_RAG:
            return "execute_multimodal"

        raise ValueError(
            f"Unsupported research tool: {decision.tool}"
        )

    @staticmethod
    def effective_top_k(state: AgentState) -> int:
        return min(
            state["request"].top_k
            * (2 ** state["attempts"]),
            20,
        )

    def execute_text(self, state: AgentState) -> dict:
        return self._execute(
            state,
            AgentTool.TEXT_RAG,
            "execute_text",
        )

    def execute_multimodal(
        self,
        state: AgentState,
    ) -> dict:
        return self._execute(
            state,
            AgentTool.MULTIMODAL_RAG,
            "execute_multimodal",
        )

    def _execute(
        self,
        state: AgentState,
        tool: AgentTool,
        node: str,
    ) -> dict:
        request = state["request"]
        decision = state["routing"]

        if decision is None or decision.tool != tool:
            raise RuntimeError(
                "Execution tool does not match routing decision."
            )

        if state["attempts"] >= request.max_attempts:
            raise RuntimeError(
                "Research execution attempt budget exhausted."
            )

        attempt = state["attempts"] + 1
        top_k = self.effective_top_k(state)

        if state["retrieval_query"] != request.query:
            raise RuntimeError(
                "Research execution must preserve the original question."
            )

        tool_options = {}
        visual_trace = ""

        if tool == AgentTool.MULTIMODAL_RAG:
            visual_strategy = (
                VisualRetrySchedule.strategy_for_attempt(
                    state["attempts"]
                )
            )

            tool_options["visual_strategy"] = visual_strategy

            visual_trace = (
                f"visual_strategy={visual_strategy}; "
                f"visual_top_k={request.visual_top_k}; "
            )

        result = self.executor.execute(
            tool=tool,
            request=request,
            retrieval_query=request.query,
            top_k=top_k,
            **tool_options,
        )

        if result.tool != tool:
            raise RuntimeError(
                "Research tool returned an unexpected response."
            )

        return {
            "attempts": attempt,
            "text_response": result.text_response,
            "multimodal_response": result.multimodal_response,
            "evidence_status": AgentEvidenceStatus.NOT_ASSESSED,
            "execution_status": AgentExecutionStatus.RUNNING,
            "error": None,
            "trace": self.append_trace(
                state,
                node=node,
                action=(
                    f"Executed {tool.value}; "
                    f"top_k={top_k}; "
                    f"{visual_trace}"
                    f"status={result.response.status}."
                ),
                duration_ms=result.execution_time_ms,
                attempt=attempt,
            ),
        }
