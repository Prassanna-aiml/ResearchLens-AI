from enum import Enum

from pydantic import BaseModel, Field, field_validator


class AgentIntent(str, Enum):
    TEXT_RESEARCH = "text_research"
    VISUAL_RESEARCH = "visual_research"


class AgentTool(str, Enum):
    TEXT_RAG = "text_rag"
    MULTIMODAL_RAG = "multimodal_rag"


class AgentEvidenceStatus(str, Enum):
    NOT_ASSESSED = "not_assessed"
    SUFFICIENT = "sufficient"
    INSUFFICIENT = "insufficient"
    INVALID = "invalid"


class AgentExecutionStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    ANSWERED = "answered"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    FAILED = "failed"


class AgentRequest(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=2000,
    )

    document_ids: list[str] = Field(
        default_factory=list,
        max_length=100,
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )

    visual_top_k: int = Field(
        default=3,
        ge=1,
        le=10,
    )

    max_attempts: int = Field(
        default=2,
        ge=1,
        le=3,
    )

    allow_visuals: bool = True

    @field_validator("query", mode="before")
    @classmethod
    def normalize_query(cls, value):
        if isinstance(value, str):
            return value.strip()

        return value

    @field_validator("document_ids")
    @classmethod
    def normalize_document_ids(
        cls,
        values: list[str],
    ) -> list[str]:
        normalized = []

        for value in values:
            value = value.strip()

            if not value:
                raise ValueError(
                    "Document identifiers cannot be blank."
                )

            normalized.append(value)

        return list(dict.fromkeys(normalized))


class AgentRoutingDecision(BaseModel):
    intent: AgentIntent
    tool: AgentTool

    reason: str = Field(
        min_length=1,
        max_length=1000,
    )


class AgentTraceEvent(BaseModel):
    sequence: int = Field(ge=1)

    node: str = Field(
        min_length=1,
        max_length=100,
    )

    action: str = Field(
        min_length=1,
        max_length=1000,
    )

    duration_ms: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
    )

    attempt: int = Field(
        default=0,
        ge=0,
        le=3,
    )
