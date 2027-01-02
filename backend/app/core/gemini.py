from google import genai
from google.genai import types

from app.core.config import settings


def create_gemini_client(
    *, timeout_ms: int | None = None, attempts: int | None = None
) -> genai.Client:
    if not settings.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    return genai.Client(
        api_key=settings.GEMINI_API_KEY,
        http_options=types.HttpOptions(
            timeout=timeout_ms or settings.GEMINI_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(
                attempts=max(1, min(3, attempts or settings.GEMINI_ATTEMPTS)),
                initial_delay=0.5,
                max_delay=2,
                http_status_codes=[502, 503, 504],
            ),
        ),
    )
