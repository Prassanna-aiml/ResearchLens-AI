from pydantic import BaseModel, Field

from app.models.chunk import DocumentChunk


class EmbeddedChunk(DocumentChunk):
    embedding: list[float] = Field(min_length=1)


class EmbeddingResult(BaseModel):
    document_id: str
    filename: str
    model_name: str
    embedding_dimension: int
    total_embeddings: int

    embeddings: list[EmbeddedChunk] = Field(default_factory=list)
