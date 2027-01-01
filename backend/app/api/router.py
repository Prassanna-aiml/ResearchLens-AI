from fastapi import APIRouter

from app.api.routes import documents, health, multimodal_rag, rag, search, visuals
from app.api.routes.agent import router as agent_router
from app.api.routes.comparison import router as comparison_router
from app.api.routes.discovery import router as discovery_router

api_router = APIRouter()

api_router.include_router(health.router)
api_router.include_router(documents.router)
api_router.include_router(search.router)
api_router.include_router(rag.router)
api_router.include_router(multimodal_rag.router)
api_router.include_router(visuals.router)

api_router.include_router(agent_router)

api_router.include_router(discovery_router)

api_router.include_router(comparison_router)
