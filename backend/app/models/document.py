from pydantic import BaseModel, Field

from app.models.section import PageSection
from app.models.visual_ingestion import VisualIngestionResult


class PageContent(BaseModel):
    sections: list[PageSection] = Field(default_factory=list)

    page_number: int
    text: str
    character_count: int
    word_count: int
    image_count: int


class DocumentMetadata(BaseModel):
    title: str = ""
    author: str = ""
    subject: str = ""
    keywords: str = ""
    creation_date: str = ""


class ParsedDocument(BaseModel):
    document_id: str
    content_sha256: str | None = Field(default=None, exclude=True)
    filename: str
    metadata: DocumentMetadata
    page_count: int
    total_characters: int
    total_words: int
    total_images: int
    pages: list[PageContent] = Field(default_factory=list)




class DocumentUploadResponse(BaseModel):
    message: str
    document_id: str
    filename: str
    page_count: int
    total_words: int
    total_characters: int
    total_images: int
    metadata: DocumentMetadata
    duplicate: bool = False
    total_chunks: int = 0
    total_embeddings: int = 0
    embedding_dimension: int = 0
    embedding_model: str = ""
    total_indexed: int = 0
    collection_name: str = ""
    indexing_status: str = "pending"

    visual_ingestion: VisualIngestionResult = Field(
        default_factory=VisualIngestionResult,
    )
