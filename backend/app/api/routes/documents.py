from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.ingestion.chunker import DocumentChunker
from app.ingestion.pdf_parser import PDFParserError
from app.models.document import DocumentUploadResponse
from app.retrieval.embeddings import EmbeddingService
from app.retrieval.vector_store import VectorStore
from app.services.document_service import (
    DocumentService,
    DocumentValidationError,
)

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

        return DocumentUploadResponse(
            message="Document processed successfully.",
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
        )

    except (DocumentValidationError, PDFParserError) as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    finally:
        await file.close()
