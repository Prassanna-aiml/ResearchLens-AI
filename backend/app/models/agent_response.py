from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

from app.models.agent import (
    AgentEvidenceStatus,
    AgentExecutionStatus,
    AgentIntent,
    AgentTool,
    AgentTraceEvent,
)
from app.models.multimodal_context import (
    MultimodalTextSource,
    MultimodalVisualSource,
)

AgentSource = Annotated[
    MultimodalTextSource | MultimodalVisualSource,
    Field(discriminator="modality"),
]


class AgentResponse(BaseModel):
    exchange_id: str | None = None
    """Public response contract for agentic research."""

    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(min_length=1)

    status: Literal[
        AgentExecutionStatus.ANSWERED,
        AgentExecutionStatus.INSUFFICIENT_EVIDENCE,
        AgentExecutionStatus.FAILED,
    ]

    intent: AgentIntent
    tool: AgentTool

    routing_reason: str = Field(
        min_length=1,
        max_length=1000,
    )

    attempts: int = Field(ge=1, le=3)
    max_attempts: int = Field(ge=1, le=3)

    evidence_status: AgentEvidenceStatus

    sources: list[AgentSource] = Field(
        default_factory=list,
    )

    cited_source_ids: list[int] = Field(
        default_factory=list,
    )

    trace: list[AgentTraceEvent] = Field(
        min_length=1,
    )

    total_time_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def validate_response(self) -> "AgentResponse":

        if not self.question.strip() or not self.answer.strip():
            raise ValueError(
                "Question and answer cannot be blank."
            )

        if self.attempts > self.max_attempts:
            raise ValueError(
                "Agent attempt budget exceeded."
            )

        expected_evidence = {
            AgentExecutionStatus.ANSWERED:
                AgentEvidenceStatus.SUFFICIENT,
            AgentExecutionStatus.INSUFFICIENT_EVIDENCE:
                AgentEvidenceStatus.INSUFFICIENT,
            AgentExecutionStatus.FAILED:
                AgentEvidenceStatus.INVALID,
        }

        if self.evidence_status != expected_evidence[self.status]:
            raise ValueError(
                "Execution and evidence statuses are inconsistent."
            )

        source_ids = [
            source.source_id
            for source in self.sources
        ]

        if source_ids != sorted(set(source_ids)):
            raise ValueError(
                "Source IDs must be unique and ordered."
            )

        if source_ids != self.cited_source_ids:
            raise ValueError(
                "Citation IDs do not match returned sources."
            )

        if self.status == AgentExecutionStatus.ANSWERED:

            if not self.sources:
                raise ValueError(
                    "Accepted answers require cited evidence."
                )

        elif self.sources:
            raise ValueError(
                "Rejected answers cannot expose evidence."
            )

        if self.tool == AgentTool.TEXT_RAG and any(
            source.modality == "visual"
            for source in self.sources
        ):
            raise ValueError(
                "Text research cannot return visual sources."
            )

        sequences = [
            event.sequence
            for event in self.trace
        ]

        if sequences != list(
            range(1, len(self.trace) + 1)
        ):
            raise ValueError(
                "Trace sequence must be contiguous."
            )

        trace_attempts = [
            event.attempt
            for event in self.trace
        ]

        if trace_attempts != sorted(trace_attempts):
            raise ValueError(
                "Trace attempts must be ordered."
            )

        if max(trace_attempts) != self.attempts:
            raise ValueError(
                "Trace attempt count mismatch."
            )

        if self.trace[-1].node != "finalize":
            raise ValueError(
                "Agent trace must end with finalization."
            )

        return self
