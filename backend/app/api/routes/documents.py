from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Path, Response, UploadFile
from fastapi.responses import FileResponse
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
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
from app.workspace.auth import require_document
from app.workspace.deletion import DeletionStatus, delete_owned
from app.workspace.ingestion import ingest_owned
from app.workspace.locking import WorkspaceReader, WorkspaceWriter

router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)

DocumentId = Annotated[str, Path(pattern=r"^[0-9a-f]{64}$")]


@router.delete(
    "/{document_id}",
    responses={
        202: {"description": "Paper is unavailable and storage cleanup will retry."},
        404: {"description": "Research document not found."},
    },
)
def delete_document(
    document_id: DocumentId, user: WorkspaceWriter, response: Response
) -> dict[str, DeletionStatus]:
    status = delete_owned(user.id, document_id)
    if status == "cleanup_pending":
        response.status_code = 202
    return {"status": status}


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
    user: WorkspaceWriter,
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
            ingest_owned,
            user.id,
            ingestion_service,
            filename=file.filename or "document.pdf",
            file_bytes=file_bytes,
            include_visuals=include_visuals,
            visual_service_override=visual_service,
        )

    except NoIndexableTextError as exc:
        raise HTTPException(
            status_code=422,
            detail="The uploaded PDF could not be processed.",
        ) from exc

    except (DocumentValidationError, PDFParserError) as exc:
        raise HTTPException(
            status_code=400,
            detail="The uploaded PDF could not be processed.",
        ) from exc

    except (ResponseHandlingException, UnexpectedResponse) as exc:
        raise HTTPException(503, "Vector storage is temporarily unavailable.") from exc

    finally:
        await file.close()


@router.get(
    "/{document_id}/pdf",
    response_class=FileResponse,
    responses={200: {"content": {"application/pdf": {}}}},
)
def get_document_pdf(
    document_id: DocumentId,
    user: WorkspaceReader,
) -> FileResponse:
    """Serve the original PDF for a local workspace document."""
    require_document(user, document_id)
    directory = settings.UPLOAD_DIR.resolve()
    pdf = directory / f"{document_id}.pdf"
    if pdf.is_symlink() or not pdf.is_file():
        raise HTTPException(status_code=404, detail="Stored PDF is unavailable.")

    return FileResponse(
        pdf,
        media_type="application/pdf",
        filename=f"{document_id}.pdf",
        headers={
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )
