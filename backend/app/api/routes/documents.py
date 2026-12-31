from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.ingestion.chunker import DocumentChunker
from app.ingestion.pdf_parser import PDFParserError
from app.models.document import DocumentUploadResponse
from app.models.visual_ingestion import VisualIngestionResult
from app.retrieval.embeddings import EmbeddingService
from app.retrieval.vector_store import VectorStore
from app.services.document_service import (
    DocumentService,
    DocumentValidationError,
)
from app.services.visual_indexing_provider import get_visual_indexing_service
from app.services.visual_indexing_service import VisualIndexingService

router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)

document_service = DocumentService()


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
)
async def upload_document(
    file: Annotated[UploadFile, File()],
    visual_service: Annotated[
        VisualIndexingService,
        Depends(get_visual_indexing_service),
    ],
    include_visuals: bool = True,
):
    try:
        max_size = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024

        file_bytes = await file.read(max_size + 1)

        if len(file_bytes) > max_size:
            raise HTTPException(
                status_code=413,
                detail="Uploaded PDF exceeds the size limit.",
            )

        parsed_document, duplicate = await run_in_threadpool(
            document_service.ingest_document,
            file.filename or "document.pdf",
            file_bytes,
        )

        chunking_result = await run_in_threadpool(
            lambda: DocumentChunker().chunk_document(parsed_document)
        )

        embedding_result = await run_in_threadpool(
            lambda: EmbeddingService().embed_document(chunking_result)
        )
        if not embedding_result.embeddings:
            raise HTTPException(
                status_code=422,
                detail="No indexable text found in the PDF.",
            )

        indexing_result = await run_in_threadpool(
            lambda: VectorStore().index_document(embedding_result)
        )

        visual_ingestion = VisualIngestionResult()

        if include_visuals:
            visual_ingestion = await run_in_threadpool(
                visual_service.index_document,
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

    except (DocumentValidationError, PDFParserError) as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    finally:
        await file.close()
