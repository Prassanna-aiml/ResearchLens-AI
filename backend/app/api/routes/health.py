import sqlite3

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.workspace.store import SCHEMA_VERSION, workspace_store

router = APIRouter(tags=["Health"])


@router.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "environment": settings.APP_ENV,
    }


@router.get("/ready")
def readiness_check():
    """Configuration readiness. Provider probes are performed out of band."""
    ready = not settings.configuration_errors()
    if ready:
        try:
            with workspace_store().connect() as db:
                ready = db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        except (sqlite3.Error, OSError):
            ready = False
    return JSONResponse(
        {"status": "ready" if ready else "unavailable"},
        status_code=200 if ready else 503,
        headers={"Cache-Control": "no-store"},
    )
