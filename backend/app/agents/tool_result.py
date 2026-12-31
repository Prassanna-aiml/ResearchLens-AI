from typing import Self

from pydantic import BaseModel, Field, model_validator

from app.models.agent import AgentTool
from app.models.multimodal_response import MultimodalRAGResponse
from app.models.rag import RAGResponse


class ResearchToolResult(BaseModel):
    tool: AgentTool

    text_response: RAGResponse | None = None

    multimodal_response: MultimodalRAGResponse | None = None

    execution_time_ms: float = Field(
        ge=0,
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def validate_response_type(self) -> Self:
        if self.tool == AgentTool.TEXT_RAG:
            if (
                self.text_response is None
                or self.multimodal_response is not None
            ):
                raise ValueError(
                    "Text RAG requires exactly one text response."
                )

        elif (
            self.multimodal_response is None
            or self.text_response is not None
        ):
            raise ValueError(
                "Multimodal RAG requires exactly one multimodal response."
            )

        return self

    @property
    def response(self) -> RAGResponse | MultimodalRAGResponse:
        if self.text_response is not None:
            return self.text_response

        if self.multimodal_response is not None:
            return self.multimodal_response

        raise RuntimeError("Tool response is unavailable.")
