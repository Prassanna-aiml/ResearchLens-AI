from fastapi import APIRouter, Depends

from app.api.routes import (
    documents,
    health,
    multimodal_rag,
    rag,
    search,
    visuals,
    workspace,
)
from app.api.routes.agent import router as agent_router
from app.api.routes.comparison import router as comparison_router
from app.api.routes.discovery import router as discovery_router
from app.workspace.auth import authenticated_user

api_router = APIRouter()
protected = APIRouter(dependencies=[Depends(authenticated_user)])

api_router.include_router(health.router)
api_router.include_router(workspace.router)
protected.include_router(documents.router)
protected.include_router(search.router)
protected.include_router(rag.router)
protected.include_router(multimodal_rag.router)
protected.include_router(visuals.router)

protected.include_router(agent_router)

protected.include_router(discovery_router)

protected.include_router(comparison_router)

api_router.include_router(protected)
