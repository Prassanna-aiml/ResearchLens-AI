from fastapi import APIRouter, HTTPException
from qdrant_client.http.exceptions import (
    ResponseHandlingException,
    UnexpectedResponse,
)
from starlette.concurrency import run_in_threadpool

from app.models.retrieval import (
    SearchRequest,
    SearchResponse,
)
from app.retrieval.semantic_search import (
    SemanticSearchService,
)
from app.workspace.auth import scope_request
from app.workspace.locking import WorkspaceReader

router = APIRouter(
    prefix="/search",
    tags=["Search"],
)


@router.post(
    "/semantic",
    response_model=SearchResponse,
)
async def semantic_search(
    request: SearchRequest,
    user: WorkspaceReader,
):
    request = await run_in_threadpool(scope_request, user, request)
    try:
        return await run_in_threadpool(lambda: SemanticSearchService().search(request))

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail="Invalid search query or configuration.",
        ) from exc

    except (
        ResponseHandlingException,
        UnexpectedResponse,
    ) as exc:
        raise HTTPException(
            status_code=503,
            detail="Vector database temporarily unavailable.",
        ) from exc
