from time import perf_counter

from google.genai import types

from app.core.config import settings
from app.core.gemini import create_gemini_client
from app.models.rag import LLMResult, TokenUsage


class LLMGenerationError(Exception):
    pass


class LLMService:
    def generate(
        self,
        prompt: str,
        system_instruction: str,
    ) -> LLMResult:
        if not prompt.strip():
            raise ValueError("Generation prompt cannot be empty.")

        client = create_gemini_client()

        start_time = perf_counter()

        try:
            response = client.models.generate_content(
                model=settings.GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=settings.GEMINI_TEMPERATURE,
                    max_output_tokens=(settings.GEMINI_MAX_OUTPUT_TOKENS),
                ),
            )

            text = response.text

            if not text or not text.strip():
                raise LLMGenerationError("Gemini returned an empty response.")

            usage = response.usage_metadata

            token_usage = TokenUsage(
                input_tokens=(usage.prompt_token_count or 0 if usage else 0),
                output_tokens=(usage.candidates_token_count or 0 if usage else 0),
                total_tokens=(usage.total_token_count or 0 if usage else 0),
            )

            elapsed_ms = (perf_counter() - start_time) * 1000

            return LLMResult(
                text=text.strip(),
                model=settings.GEMINI_MODEL,
                generation_time_ms=round(elapsed_ms, 2),
                usage=token_usage,
            )

        finally:
            client.close()
