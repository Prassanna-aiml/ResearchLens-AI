from typing import ClassVar

from pydantic import Field, field_validator, model_validator

from app.models.comparison import (
    ComparisonDimension,
    ComparisonModel,
    ComparisonRequest,
)


class PlannedComparisonQuery(ComparisonModel):
    """A focused retrieval query for one comparison dimension."""

    dimension: ComparisonDimension

    query: str = Field(
        min_length=1,
        max_length=2000,
    )

    @field_validator("query", mode="before")
    @classmethod
    def normalize_query(cls, value):
        if isinstance(value, str):
            return " ".join(value.split())

        return value


class ComparisonQueryPlan(ComparisonModel):
    """Ordered collection of dimension-specific queries."""

    original_query: str = Field(
        min_length=1,
        max_length=2000,
    )

    queries: list[PlannedComparisonQuery] = Field(
        min_length=1,
        max_length=8,
    )

    @model_validator(mode="after")
    def validate_unique_dimensions(self):
        dimensions = [item.dimension for item in self.queries]

        if len(dimensions) != len(set(dimensions)):
            raise ValueError("Planned comparison dimensions must be unique.")

        return self


class ComparisonQueryPlanner:
    """Deterministic, dimension-aware research query planner."""

    MAX_QUERY_LENGTH = 2000

    DIMENSION_FOCUS: ClassVar[dict[ComparisonDimension, str]] = {
        ComparisonDimension.ARCHITECTURE: (
            "model architecture, structural components, "
            "layers, attention mechanisms and data flow"
        ),
        ComparisonDimension.METHODOLOGY: (
            "proposed method, algorithm, mathematical formulation, "
            "training procedure and implementation"
        ),
        ComparisonDimension.CONTRIBUTIONS: (
            "novel contributions, proposed innovations, "
            "improvements and differences from prior work"
        ),
        ComparisonDimension.EXPERIMENTAL_RESULTS: (
            "experimental results, evaluation datasets, benchmarks, "
            "metrics, baselines and experimental conditions"
        ),
        ComparisonDimension.COMPUTATIONAL_COMPLEXITY: (
            "computational complexity, time complexity, "
            "operation counts, FLOPs and computational cost"
        ),
        ComparisonDimension.MEMORY_EFFICIENCY: (
            "memory efficiency, space complexity, memory footprint, "
            "storage requirements and KV cache"
        ),
        ComparisonDimension.LIMITATIONS: (
            "documented limitations, assumptions, weaknesses, "
            "failure cases and evaluation constraints"
        ),
        ComparisonDimension.RESEARCH_GAPS: (
            "future work, open research problems, "
            "unresolved challenges and documented research gaps"
        ),
    }

    @staticmethod
    def normalize_text(value: str) -> str:
        return " ".join(value.split())

    def build_query(
        self,
        original_query: str,
        dimension: ComparisonDimension,
    ) -> PlannedComparisonQuery:
        normalized_query = self.normalize_text(original_query)

        if not normalized_query:
            raise ValueError("Original comparison query cannot be empty.")

        focus = self.DIMENSION_FOCUS[dimension]

        prefix = f"Research focus: {focus}. Question: "

        available_length = self.MAX_QUERY_LENGTH - len(prefix)

        bounded_question = normalized_query[:available_length].rstrip()

        query = f"{prefix}{bounded_question}"

        return PlannedComparisonQuery(
            dimension=dimension,
            query=query,
        )

    def plan(
        self,
        request: ComparisonRequest,
    ) -> ComparisonQueryPlan:
        queries = [
            self.build_query(
                original_query=request.query,
                dimension=dimension,
            )
            for dimension in request.dimensions
        ]

        return ComparisonQueryPlan(
            original_query=request.query,
            queries=queries,
        )
