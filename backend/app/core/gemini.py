from google import genai
from google.genai import types

from app.core.config import settings


def create_gemini_client() -> genai.Client:
    if not settings.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    return genai.Client(
        api_key=settings.GEMINI_API_KEY,
        http_options=types.HttpOptions(
            timeout=settings.GEMINI_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(
                attempts=max(1, min(3, settings.GEMINI_ATTEMPTS)),
                initial_delay=0.5,
                max_delay=2,
                http_status_codes=[502, 503, 504],
            ),
        ),
    )
