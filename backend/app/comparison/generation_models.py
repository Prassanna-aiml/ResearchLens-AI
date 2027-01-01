from google.genai import types
from pydantic import Field, field_validator, model_validator

from app.models.comparison import (
    ComparabilityStatus,
    ComparisonDimension,
    ComparisonModel,
    DimensionComparison,
    Duration,
    FindingStatus,
)
from app.models.rag import TokenUsage


class GeneratedComparison(ComparisonModel):
    """Untrusted structured comparison produced by the LLM."""

    comparisons: list[DimensionComparison] = Field(
        min_length=1,
        max_length=8,
    )

    summary: str = Field(
        min_length=1,
        max_length=6000,
    )

    limitations: list[str] = Field(
        default_factory=list,
        max_length=20,
    )

    @field_validator("summary")
    @classmethod
    def validate_summary(cls, value):
        value = value.strip()

        if not value:
            raise ValueError("Generated summary cannot be empty.")

        return value

    @field_validator("limitations")
    @classmethod
    def validate_limitations(cls, value):
        normalized = []

        for limitation in value:
            limitation = limitation.strip()

            if not limitation:
                raise ValueError("Generated limitations cannot be empty.")

            if len(limitation) > 2000:
                raise ValueError("Generated limitation is too long.")

            normalized.append(limitation)

        return normalized

    @model_validator(mode="after")
    def validate_dimensions(self):
        dimensions = [comparison.dimension for comparison in self.comparisons]

        if len(dimensions) != len(set(dimensions)):
            raise ValueError("Generated comparison dimensions must be unique.")

        return self


class ComparisonGenerationResult(ComparisonModel):
    """Generated comparison with backend-controlled metadata."""

    generated: GeneratedComparison

    model: str = Field(
        min_length=1,
        max_length=200,
    )

    generation_time_ms: Duration

    usage: TokenUsage = Field(
        default_factory=TokenUsage,
    )

    @field_validator("model")
    @classmethod
    def validate_model(cls, value):
        value = value.strip()

        if not value:
            raise ValueError("Generation model cannot be empty.")

        return value

    @model_validator(mode="after")
    def validate_usage(self):
        counts = [
            self.usage.input_tokens,
            self.usage.output_tokens,
            self.usage.total_tokens,
        ]

        if any(count < 0 for count in counts):
            raise ValueError("Token usage cannot be negative.")

        return self


def string_schema(
    enum: list[str] | None = None,
) -> types.Schema:
    return types.Schema(
        type=types.Type.STRING,
        enum=enum,
    )


def source_ids_schema() -> types.Schema:
    return types.Schema(
        type=types.Type.ARRAY,
        items=types.Schema(
            type=types.Type.INTEGER,
        ),
    )


def limitations_schema() -> types.Schema:
    return types.Schema(
        type=types.Type.ARRAY,
        items=string_schema(),
    )


def build_finding_schema() -> types.Schema:
    return types.Schema(
        type=types.Type.OBJECT,
        properties={
            "document_id": string_schema(),
            "status": string_schema([status.value for status in FindingStatus]),
            "finding": string_schema(),
            "source_ids": source_ids_schema(),
        },
        required=[
            "document_id",
            "status",
            "finding",
            "source_ids",
        ],
    )


def build_dimension_schema() -> types.Schema:
    return types.Schema(
        type=types.Type.OBJECT,
        properties={
            "dimension": string_schema(
                [dimension.value for dimension in ComparisonDimension]
            ),
            "findings": types.Schema(
                type=types.Type.ARRAY,
                items=build_finding_schema(),
            ),
            "comparability": string_schema(
                [status.value for status in ComparabilityStatus]
            ),
            "synthesis": string_schema(),
            "source_ids": source_ids_schema(),
            "limitations": limitations_schema(),
        },
        required=[
            "dimension",
            "findings",
            "comparability",
            "synthesis",
            "source_ids",
            "limitations",
        ],
    )


def build_comparison_response_schema() -> types.Schema:
    """Build an explicit Gemini-compatible response schema."""

    return types.Schema(
        type=types.Type.OBJECT,
        properties={
            "comparisons": types.Schema(
                type=types.Type.ARRAY,
                items=build_dimension_schema(),
            ),
            "summary": string_schema(),
            "limitations": limitations_schema(),
        },
        required=[
            "comparisons",
            "summary",
            "limitations",
        ],
    )
