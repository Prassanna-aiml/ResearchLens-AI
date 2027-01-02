from collections.abc import Callable
from time import perf_counter

from google.genai import types
from pydantic import ValidationError

from app.comparison.context_builder import (
    ComparisonContextResult,
)
from app.comparison.generation_models import (
    ComparisonGenerationResult,
    GeneratedComparison,
    build_comparison_response_schema,
)
from app.comparison.generation_prompt import (
    ComparisonPromptBuilder,
)
from app.core.config import settings
from app.core.gemini import create_gemini_client
from app.models.comparison import ComparisonRequest
from app.models.rag import TokenUsage


class ComparisonGenerationError(RuntimeError):
    """Structured comparison generation failed."""


class ComparisonGenerationService:
    """Generate structured scientific comparisons using Gemini."""

    DEFAULT_MAX_OUTPUT_TOKENS = 8192

    MAX_RESPONSE_CHARACTERS = 500_000

    def __init__(
        self,
        client_factory: Callable | None = None,
        prompt_builder: ComparisonPromptBuilder | None = None,
        model: str | None = None,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ):
        if (
            type(max_output_tokens) is not int
            or max_output_tokens < 1
            or max_output_tokens > 32768
        ):
            raise ValueError("Invalid comparison output-token budget.")

        self.model = (settings.GEMINI_MODEL if model is None else model).strip()

        if not self.model:
            raise ValueError("Comparison generation model cannot be empty.")

        self.max_output_tokens = max_output_tokens

        self.client_factory = (
            client_factory if client_factory is not None else self.create_client
        )

        self.prompt_builder = (
            prompt_builder if prompt_builder is not None else ComparisonPromptBuilder()
        )

    @staticmethod
    def create_client():
        return create_gemini_client()

    def build_config(self) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=(self.prompt_builder.build_system_instruction()),
            temperature=settings.GEMINI_TEMPERATURE,
            max_output_tokens=self.max_output_tokens,
            response_mime_type="application/json",
            response_schema=(build_comparison_response_schema()),
        )

    @staticmethod
    def extract_usage(response) -> TokenUsage:
        metadata = getattr(
            response,
            "usage_metadata",
            None,
        )

        if metadata is None:
            return TokenUsage()

        def read_count(field: str) -> int:
            value = getattr(metadata, field, None)

            if value is None:
                return 0

            if type(value) is not int or value < 0:
                raise ComparisonGenerationError("Invalid Gemini token usage metadata.")

            return value

        return TokenUsage(
            input_tokens=read_count("prompt_token_count"),
            output_tokens=read_count("candidates_token_count"),
            total_tokens=read_count("total_token_count"),
        )

    @staticmethod
    def validate_finish_reason(response) -> None:
        candidates = getattr(
            response,
            "candidates",
            None,
        )

        if not candidates:
            raise ComparisonGenerationError("Gemini returned no comparison candidates.")

        if len(candidates) != 1:
            raise ComparisonGenerationError(
                "Unexpected number of comparison candidates."
            )

        reason = getattr(
            candidates[0],
            "finish_reason",
            None,
        )

        if reason != types.FinishReason.STOP:
            raise ComparisonGenerationError(
                "Gemini did not complete comparison generation."
            )

    @classmethod
    def parse_response(
        cls,
        response,
    ) -> GeneratedComparison:
        cls.validate_finish_reason(response)

        try:
            text = response.text
        except (AttributeError, TypeError, ValueError) as exc:
            raise ComparisonGenerationError(
                "Unable to read Gemini comparison output."
            ) from exc

        if not isinstance(text, str) or not text.strip():
            raise ComparisonGenerationError("Gemini returned an empty comparison.")

        if len(text) > cls.MAX_RESPONSE_CHARACTERS:
            raise ComparisonGenerationError(
                "Gemini comparison exceeds response size limit."
            )

        try:
            return GeneratedComparison.model_validate_json(text)
        except ValidationError as exc:
            raise ComparisonGenerationError(
                "Gemini returned invalid structured comparison."
            ) from exc

    @staticmethod
    def order_findings(
        request: ComparisonRequest, generated: GeneratedComparison
    ) -> GeneratedComparison:
        """Canonicalize order without filling gaps or changing citations."""
        by_dimension = {item.dimension: item for item in generated.comparisons}
        if by_dimension.keys() != set(request.dimensions):
            return generated
        comparisons = []
        for dimension in request.dimensions:
            comparison = by_dimension[dimension]
            findings = {finding.document_id: finding for finding in comparison.findings}
            if findings.keys() != set(request.document_ids):
                return generated
            comparisons.append(
                comparison.model_copy(
                    update={
                        "findings": [findings[paper] for paper in request.document_ids]
                    }
                )
            )
        return generated.model_copy(update={"comparisons": comparisons})

    def generate(
        self,
        request: ComparisonRequest,
        context: ComparisonContextResult,
    ) -> ComparisonGenerationResult:
        prompt = self.prompt_builder.build_prompt(
            request,
            context,
        )

        config = self.build_config()

        started = perf_counter()

        client = self.client_factory()

        try:
            response = client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )

            generated = self.order_findings(request, self.parse_response(response))

            usage = self.extract_usage(response)

        finally:
            client.close()

        elapsed_ms = (perf_counter() - started) * 1000

        return ComparisonGenerationResult(
            generated=generated,
            model=self.model,
            generation_time_ms=elapsed_ms,
            usage=usage,
        )
