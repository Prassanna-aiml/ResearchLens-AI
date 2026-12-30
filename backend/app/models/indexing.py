from pydantic import BaseModel, Field


class IndexingResult(BaseModel):
    document_id: str
    filename: str
    collection_name: str

    total_indexed: int = Field(ge=0)
    embedding_dimension: int = Field(gt=0)

    status: str = "indexed"
