import logging
from contextlib import asynccontextmanager

from anyio import create_task_group
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.router import api_router
from app.core.config import settings
from app.core.http_security import ResearchAPIGuard
from app.core.qdrant import get_qdrant_client
from app.workspace.deletion import recover_document_deletions
from app.workspace.store import workspace_store


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.APP_ENV == "production":
        issues = settings.configuration_errors()
        if issues:
            raise RuntimeError(" ".join(issues))
    workspace_store().migrate()
    # Provider HTTP debug logs can contain request metadata and URLs.
    for name in ("httpx", "httpcore", "google.genai"):
        logging.getLogger(name).setLevel(logging.WARNING)
    try:
        async with create_task_group() as tasks:
            tasks.start_soon(recover_document_deletions)
            try:
                yield
            finally:
                tasks.cancel_scope.cancel()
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
    docs_url=None if settings.APP_ENV == "production" else "/docs",
    redoc_url=None if settings.APP_ENV == "production" else "/redoc",
    openapi_url=None if settings.APP_ENV == "production" else "/openapi.json",
)


# The web client reaches the API through the same HTTPS origin.
app.add_middleware(ResearchAPIGuard)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "detail": [
                {"loc": entry["loc"], "msg": entry["msg"], "type": entry["type"]}
                for entry in exc.errors()
            ]
        },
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
