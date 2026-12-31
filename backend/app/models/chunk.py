from pydantic import BaseModel, Field

from app.models.section import SectionMetadata


class DocumentChunk(BaseModel):
    section: SectionMetadata | None = None

    chunk_id: str
    document_id: str
    filename: str

    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)

    text: str = Field(min_length=1)
    token_count: int = Field(gt=0)
    character_count: int = Field(gt=0)

    start_token: int = Field(ge=0)
    end_token: int = Field(gt=0)


class ChunkingResult(BaseModel):
    document_id: str
    filename: str
    total_chunks: int
    chunk_size: int
    chunk_overlap: int
    chunks: list[DocumentChunk] = Field(default_factory=list)
