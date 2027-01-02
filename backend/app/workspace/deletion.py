"""Hide an owned document before cleaning its storage, with durable retries."""

import logging
import shutil
from typing import Literal

from anyio import sleep
from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.multimodal.asset_store import VisualAssetStore
from app.multimodal.visual_vector_store import VISUAL_COLLECTION_NAME
from app.retrieval.vector_store import VectorStore
from app.workspace.locking import workspace_lock
from app.workspace.store import workspace_store

logger = logging.getLogger(__name__)

DeletionStatus = Literal["deleted", "cleanup_pending"]


def remove_document_storage(document_id: str) -> None:
    VisualAssetStore.validate_identifier(document_id)
    for collection in (settings.QDRANT_COLLECTION, VISUAL_COLLECTION_NAME):
        VectorStore(collection_name=collection).delete_document_points(document_id)

    uploads = settings.UPLOAD_DIR.resolve()
    (uploads / f"{document_id}.pdf").unlink(missing_ok=True)
    for temporary in uploads.glob(f".{document_id}-*.tmp"):
        temporary.unlink(missing_ok=True)
    visuals = VisualAssetStore().document_directory(document_id)
    try:
        shutil.rmtree(visuals)
    except FileNotFoundError:
        if visuals.exists():
            raise


def delete_owned(owner: str, document_id: str) -> DeletionStatus:
    store = workspace_store()
    completed = store.begin_deletion(owner, document_id)
    if completed is None:
        raise HTTPException(404, "Research document not found.")
    if not completed:
        try:
            remove_document_storage(document_id)
            store.finish_deletion(owner, document_id)
        except Exception as exc:  # noqa: BLE001 - the committed tombstone is the retry record
            logger.warning("Document cleanup deferred: %s", type(exc).__name__)
            return "cleanup_pending"
    return "deleted"


async def recover_document_deletions() -> None:
    while True:
        try:
            pending = await run_in_threadpool(workspace_store().pending_deletions)
            for owner, document_id in pending:
                async with workspace_lock(owner, write=True):
                    await run_in_threadpool(delete_owned, owner, document_id)
        except Exception as exc:  # noqa: BLE001 - keep retrying after transient store errors
            logger.warning("Document cleanup recovery deferred: %s", type(exc).__name__)
        await sleep(60)
