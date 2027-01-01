from app.ingestion.chunker import DocumentChunker
from app.models.document import DocumentUploadResponse
from app.models.visual_ingestion import VisualIngestionResult
from app.retrieval.embeddings import EmbeddingService
from app.retrieval.vector_store import VectorStore
from app.services.document_service import DocumentService, DocumentValidationError
from app.services.visual_indexing_provider import (
    get_visual_indexing_service,
)
from app.services.visual_indexing_service import (
    VisualIndexingService,
)


class NoIndexableTextError(ValueError):
    """Raised when a PDF contains no indexable text."""


class DocumentIngestionService:
    """Coordinate reusable text and visual PDF ingestion."""

    def __init__(
        self,
        document_service: DocumentService | None = None,
        chunker: DocumentChunker | None = None,
        embedding_service: EmbeddingService | None = None,
        vector_store: VectorStore | None = None,
        visual_service: VisualIndexingService | None = None,
    ):
        self.document_service = (
            document_service if document_service is not None else DocumentService()
        )

        self._chunker = chunker
        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self._visual_service = visual_service

    def ingest(
        self,
        filename: str,
        file_bytes: bytes,
        include_visuals: bool = True,
        visual_service_override: VisualIndexingService | None = None,
        *,
        document_id: str | None = None,
    ) -> DocumentUploadResponse:
        identity = {"document_id": document_id} if document_id else {}
        parsed_document, duplicate = self.document_service.ingest_document(
            filename,
            file_bytes,
            **identity,
        )

        chunker = self._chunker if self._chunker is not None else DocumentChunker()

        chunking_result = chunker.chunk_document(parsed_document)

        if chunking_result.total_chunks > 1500:
            raise DocumentValidationError("The PDF exceeds the supported text volume.")

        embedding_service = (
            self._embedding_service
            if self._embedding_service is not None
            else EmbeddingService()
        )

        embedding_result = embedding_service.embed_document(chunking_result)

        if not embedding_result.embeddings:
            raise NoIndexableTextError("No indexable text found in the PDF.")

        vector_store = (
            self._vector_store if self._vector_store is not None else VectorStore()
        )

        indexing_result = vector_store.index_document(embedding_result)

        visual_ingestion = VisualIngestionResult()

        if include_visuals:
            visual_service = visual_service_override

            if visual_service is None:
                visual_service = (
                    self._visual_service
                    if self._visual_service is not None
                    else get_visual_indexing_service()
                )

            visual_ingestion = visual_service.index_document(
                file_bytes,
                parsed_document,
            )

        message = "Document processed successfully."

        if visual_ingestion.status == "failed":
            message = (
                "Document text indexed successfully, "
                "but scientific visual processing failed."
            )

        return DocumentUploadResponse(
            message=message,
            document_id=parsed_document.document_id,
            filename=parsed_document.filename,
            page_count=parsed_document.page_count,
            total_words=parsed_document.total_words,
            total_characters=parsed_document.total_characters,
            total_images=parsed_document.total_images,
            metadata=parsed_document.metadata,
            duplicate=duplicate,
            total_chunks=chunking_result.total_chunks,
            total_embeddings=embedding_result.total_embeddings,
            embedding_dimension=embedding_result.embedding_dimension,
            embedding_model=embedding_result.model_name,
            total_indexed=indexing_result.total_indexed,
            collection_name=indexing_result.collection_name,
            indexing_status=indexing_result.status,
            visual_ingestion=visual_ingestion,
        )
