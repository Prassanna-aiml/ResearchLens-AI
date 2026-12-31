from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    # Application settings
    APP_NAME: str = "ResearchLens AI"
    APP_VERSION: str = "0.1.0"
    APP_ENV: str = "development"
    DEBUG: bool = False

    # API settings
    API_V1_PREFIX: str = "/api/v1"

    # Server settings
    HOST: str = "127.0.0.1"
    PORT: int = 8000

    # Gemini configuration
    GEMINI_API_KEY: str = ""

    # Qdrant configuration
    QDRANT_URL: str = ""
    QDRANT_API_KEY: str = ""
    QDRANT_COLLECTION: str = "researchlens_papers_section_v1"

    # Document ingestion settings
    MAX_UPLOAD_SIZE_MB: int = 25
    MAX_PDF_PAGES: int = 300
    UPLOAD_DIR: Path = BASE_DIR / "storage" / "uploads"

    # Embedding and chunking settings
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    CHUNK_SIZE: int = 220
    CHUNK_OVERLAP: int = 40

    # Embedding inference settings
    EMBEDDING_DIMENSION: int = 384
    EMBEDDING_BATCH_SIZE: int = 32
    EMBEDDING_DEVICE: str = "auto"

    # Qdrant indexing settings
    QDRANT_TIMEOUT: int = 30
    QDRANT_BATCH_SIZE: int = 64

    # Semantic retrieval settings
    RETRIEVAL_TOP_K: int = 5
    RETRIEVAL_MAX_TOP_K: int = 20
    RETRIEVAL_SCORE_THRESHOLD: float = 0.30

    # Reciprocal Rank Fusion
    RRF_K: int = 60

    # Cross-encoder reranking
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    RERANKER_DEVICE: str = "auto"
    RERANKER_BATCH_SIZE: int = 8
    RERANKER_MAX_LENGTH: int = 512
    RERANKER_CANDIDATE_TOP_K: int = 20



    # Gemini LLM settings
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_TEMPERATURE: float = 0.2
    GEMINI_MAX_OUTPUT_TOKENS: int = 4096
    GEMINI_TIMEOUT_MS: int = 60000

    # RAG settings
    RAG_MAX_CONTEXT_CHARS: int = 24000

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
