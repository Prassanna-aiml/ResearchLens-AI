from functools import lru_cache

from qdrant_client import QdrantClient

from app.core.config import settings


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    if settings.QDRANT_PATH is not None:
        return QdrantClient(
            path=str(settings.QDRANT_PATH), force_disable_check_same_thread=True
        )

    if not settings.QDRANT_URL:
        raise RuntimeError("QDRANT_URL is not configured.")

    if not settings.QDRANT_API_KEY:
        raise RuntimeError("QDRANT_API_KEY is not configured.")

    return QdrantClient(
        url=settings.QDRANT_URL,
        api_key=settings.QDRANT_API_KEY,
        timeout=settings.QDRANT_TIMEOUT,
        prefer_grpc=False,
    )
