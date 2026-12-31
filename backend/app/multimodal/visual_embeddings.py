from app.core.config import settings
from app.models.visual_retrieval import (
    EmbeddedVisualRepresentation,
    VisualEmbeddingResult,
    VisualRepresentationResult,
)
from app.retrieval.embeddings import EmbeddingService


class VisualEmbeddingService:
    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
    ):
        self.embedding_service = (
            embedding_service
            if embedding_service is not None
            else EmbeddingService()
        )

    def embed(
        self,
        result: VisualRepresentationResult,
    ) -> VisualEmbeddingResult:

        representations = result.representations

        texts = [
            representation.text
            for representation in representations
        ]

        vectors = self.embedding_service.encode_texts(
            texts
        )

        if len(vectors) != len(representations):
            raise ValueError(
                "Visual embedding count mismatch."
            )

        embeddings = [
            EmbeddedVisualRepresentation(
                **representation.model_dump(),
                embedding=vector,
            )
            for representation, vector in zip(
                representations,
                vectors,
                strict=True,
            )
        ]

        return VisualEmbeddingResult(
            document_id=result.document_id,
            filename=result.filename,
            model_name=settings.EMBEDDING_MODEL,
            embedding_dimension=(
                self.embedding_service.dimension
            ),
            total_assets=result.total_assets,
            total_embeddings=len(embeddings),
            max_tokens=result.max_tokens,
            embeddings=embeddings,
        )
