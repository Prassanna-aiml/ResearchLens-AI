from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.ingestion.pdf_parser import PDFParserError
from app.models.document import DocumentUploadResponse
from app.services.document_service import DocumentValidationError
from app.services.ingestion_provider import (
    get_document_ingestion_service,
)
from app.services.ingestion_service import (
    DocumentIngestionService,
    NoIndexableTextError,
)
from app.services.visual_indexing_provider import (
    get_visual_indexing_service,
)
from app.services.visual_indexing_service import (
    VisualIndexingService,
)

router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)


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
    ingestion_service: Annotated[
        DocumentIngestionService,
        Depends(get_document_ingestion_service),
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

        return await run_in_threadpool(
            ingestion_service.ingest,
            filename=file.filename or "document.pdf",
            file_bytes=file_bytes,
            include_visuals=include_visuals,
            visual_service_override=visual_service,
        )

    except NoIndexableTextError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except (DocumentValidationError, PDFParserError) as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    finally:
        await file.close()
