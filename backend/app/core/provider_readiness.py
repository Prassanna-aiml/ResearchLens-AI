"""Validate local settings and probe provider metadata without generation."""

import argparse

from google.genai.errors import APIError
from pydantic import ValidationError
from pydantic_settings import SettingsError
from qdrant_client import models
from qdrant_client.http.exceptions import UnexpectedResponse


def check_gemini(model_name: str) -> bool:
    from app.core.gemini import create_gemini_client

    try:
        with create_gemini_client(timeout_ms=8000, attempts=1) as client:
            model = client.models.get(model=model_name)
        if model.name and "generateContent" in (model.supported_actions or []):
            print("Gemini: credentials and configured generation model verified.")
            return True
        print("Gemini: the configured model did not advertise generation.")
    except APIError as exc:
        print(f"Gemini: metadata check returned HTTP {exc.code}.")
    except Exception as exc:  # noqa: BLE001 - never echo provider exception text
        print(f"Gemini: metadata check failed ({type(exc).__name__}).")
    return False


def check_qdrant() -> bool:
    from app.core.config import settings
    from app.core.qdrant import get_qdrant_client

    try:
        client = get_qdrant_client()
        try:
            if settings.QDRANT_PATH is not None and not client.collection_exists(
                settings.QDRANT_COLLECTION
            ):
                print(
                    "Qdrant: local index available. The first upload will create the collection."
                )
                return True
            collection = client.get_collection(settings.QDRANT_COLLECTION)
        finally:
            client.close()
        vectors = collection.config.params.vectors
        if (
            isinstance(vectors, models.VectorParams)
            and vectors.size == settings.EMBEDDING_DIMENSION
            and vectors.distance == models.Distance.COSINE
        ):
            print(
                "Qdrant: configured text collection and embedding dimensions verified."
            )
            return True
        print("Qdrant: the text collection vector configuration is incompatible.")
    except UnexpectedResponse as exc:
        if exc.status_code == 404:
            print(
                "Qdrant: cluster reached. The first upload will create the collection."
            )
            return True
        print(f"Qdrant: collection check returned HTTP {exc.status_code}.")
    except Exception as exc:  # noqa: BLE001 - never echo endpoint or credentials
        if settings.QDRANT_PATH is not None:
            print(
                "Qdrant: local index check failed. Stop the local app before probing."
            )
        else:
            print(f"Qdrant: collection check failed ({type(exc).__name__}).")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-only", action="store_true")
    args = parser.parse_args()
    try:
        from app.core.config import settings
    except (ValidationError, SettingsError):
        print(
            "Local settings could not be parsed. Check the variable types in backend/.env.example."
        )
        return 1

    issues = settings.configuration_errors()
    if settings.APP_ENV == "production":
        issues.append("Local HTTP startup requires APP_ENV=development.")
    if settings.API_V1_PREFIX != "/api/v1":
        issues.append("Local startup requires API_V1_PREFIX=/api/v1.")
    if issues:
        for issue in issues:
            print(issue)
        return 1
    if args.config_only:
        print("Local provider settings are configured.")
        return 0
    settings.QDRANT_TIMEOUT = min(8, settings.QDRANT_TIMEOUT)
    gemini_ok = check_gemini(settings.GEMINI_MODEL)
    qdrant_ok = check_qdrant()
    return 0 if gemini_ok and qdrant_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
