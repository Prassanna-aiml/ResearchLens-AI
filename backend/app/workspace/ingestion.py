import hashlib
from threading import Lock

from fastapi import HTTPException

from app.models.document import DocumentUploadResponse
from app.services.ingestion_service import DocumentIngestionService
from app.services.visual_indexing_service import VisualIndexingService
from app.workspace.store import DocumentCleanupPending, workspace_store

# Each reservation remains unavailable to readers until its index and metadata
# are committed. Retry uses the same ID and deterministic vector point IDs.
_ingestion_lock = Lock()


def ingest_owned(
    owner: str,
    service: DocumentIngestionService,
    *,
    filename: str,
    file_bytes: bytes,
    include_visuals: bool = True,
    visual_service_override: VisualIndexingService | None = None,
    arxiv_id: str | None = None,
) -> DocumentUploadResponse:
    store = workspace_store()
    digest = hashlib.sha256(file_bytes).hexdigest()
    # Browser filenames are presentation data only.
    filename = filename.replace("\\", "/").rsplit("/", 1)[-1][:255]
    service.document_service.validate_document(filename, file_bytes)
    with _ingestion_lock:
        try:
            document_id, saved = store.reserve(owner, digest)
        except DocumentCleanupPending as exc:
            raise HTTPException(
                409, "Wait for the previous copy to finish deleting."
            ) from exc
        if saved is not None:
            response = DocumentUploadResponse.model_validate(saved)
            if not include_visuals or response.visual_ingestion.status in {
                "indexed",
                "no_visuals",
            }:
                if arxiv_id:
                    store.finish(document_id, saved, arxiv_id)
                return response.model_copy(update={"duplicate": True})
        if saved is None and len(store.document_ids(owner)) >= 20:
            raise HTTPException(409, "The workspace holds up to 20 research documents.")
        if saved is not None:
            filename = saved["filename"]
        try:
            response = service.ingest(
                filename=filename,
                file_bytes=file_bytes,
                include_visuals=include_visuals,
                visual_service_override=visual_service_override,
                document_id=document_id,
            )
            response = response.model_copy(update={"duplicate": saved is not None})
            store.finish(document_id, response.model_dump(mode="json"), arxiv_id)
        except Exception:
            if saved is None:
                store.fail(document_id)
            raise
        return response
