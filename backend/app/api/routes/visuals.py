from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Response
from starlette.concurrency import run_in_threadpool

from app.models.visual_manifest import VisualManifest
from app.multimodal.asset_store import (
    VisualAssetStore,
    VisualStorageError,
)
from app.workspace.auth import require_document
from app.workspace.locking import WorkspaceReader

router = APIRouter(
    prefix="/documents",
    tags=["Scientific Visuals"],
)


SHA256_PATTERN = r"^[a-f0-9]{64}$"

DocumentIdentifier = Annotated[
    str,
    Path(pattern=SHA256_PATTERN),
]

AssetIdentifier = Annotated[
    str,
    Path(pattern=SHA256_PATTERN),
]


def get_visual_asset_store() -> VisualAssetStore:
    return VisualAssetStore()


def load_available_manifest(
    store: VisualAssetStore,
    document_id: str,
) -> VisualManifest:
    try:
        path = store.manifest_path(document_id)

        if not path.is_file():
            raise HTTPException(
                status_code=404,
                detail="Scientific visual manifest not found.",
            )

        return store.load_manifest(document_id)

    except (VisualStorageError, OSError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Scientific visual storage is unavailable.",
        ) from exc


@router.get(
    "/{document_id}/visuals",
    response_model=VisualManifest,
)
async def list_document_visuals(
    document_id: DocumentIdentifier,
    store: Annotated[
        VisualAssetStore,
        Depends(get_visual_asset_store),
    ],
    user: WorkspaceReader,
):
    await run_in_threadpool(require_document, user, document_id)
    return await run_in_threadpool(
        load_available_manifest,
        store,
        document_id,
    )


def load_available_image(
    store: VisualAssetStore,
    document_id: str,
    asset_id: str,
) -> bytes:
    manifest = load_available_manifest(
        store,
        document_id,
    )

    if not any(item.asset.asset_id == asset_id for item in manifest.visuals):
        raise HTTPException(
            status_code=404,
            detail="Scientific visual not found.",
        )

    try:
        return store.load_image(
            document_id,
            asset_id,
        )

    except (VisualStorageError, OSError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Scientific visual image is unavailable.",
        ) from exc


@router.get(
    "/{document_id}/visuals/{asset_id}",
    response_class=Response,
    responses={
        200: {
            "content": {
                "image/png": {},
            },
            "description": "Original scientific visual.",
        },
    },
)
async def get_document_visual(
    document_id: DocumentIdentifier,
    asset_id: AssetIdentifier,
    store: Annotated[
        VisualAssetStore,
        Depends(get_visual_asset_store),
    ],
    user: WorkspaceReader,
):
    await run_in_threadpool(require_document, user, document_id)
    image_bytes = await run_in_threadpool(
        load_available_image,
        store,
        document_id,
        asset_id,
    )

    return Response(
        content=image_bytes,
        media_type="image/png",
        headers={
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )
