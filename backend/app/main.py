import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.core.config import settings
from app.core.qdrant import get_qdrant_client


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.APP_ENV == "production":
        issues = settings.configuration_errors()
        if issues:
            raise RuntimeError(" ".join(issues))
    # Provider HTTP debug logs can contain request metadata and URLs.
    for name in ("httpx", "httpcore", "google.genai"):
        logging.getLogger(name).setLevel(logging.WARNING)
    try:
        yield
    finally:
        if get_qdrant_client.cache_info().currsize:
            get_qdrant_client().close()
            get_qdrant_client.cache_clear()


app = FastAPI(
    lifespan=lifespan,
    title=settings.APP_NAME,
    description=("Multimodal and Agentic RAG-powered Research Intelligence Platform"),
    version=settings.APP_VERSION,
    debug=settings.DEBUG and settings.APP_ENV != "production",
    docs_url="/docs",
    redoc_url="/redoc",
)


# Cross-Origin Resource Sharing
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Register versioned API routes
app.include_router(
    api_router,
    prefix=settings.API_V1_PREFIX,
)


@app.get("/", tags=["Root"])
async def root():
    return {
        "message": "Welcome to ResearchLens AI",
        "version": settings.APP_VERSION,
        "documentation": "/docs",
        "health": f"{settings.API_V1_PREFIX}/health",
    }
