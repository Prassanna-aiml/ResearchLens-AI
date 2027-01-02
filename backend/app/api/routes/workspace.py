import secrets
import sqlite3
from typing import Annotated

from fastapi import APIRouter, Cookie, HTTPException, Response

from app.core.config import settings
from app.workspace.auth import (
    SESSION_COOKIE,
    Credentials,
    CurrentUser,
    User,
    create_session,
    hash_password,
    require_document,
    token_digest,
    verify_password,
)
from app.workspace.locking import WorkspaceReader
from app.workspace.store import workspace_store

router = APIRouter(tags=["Workspace"])


def sign_in(response: Response, user: User) -> User:
    response.set_cookie(
        SESSION_COOKIE,
        create_session(user.id),
        max_age=settings.SESSION_TTL_SECONDS,
        httponly=True,
        secure=settings.APP_ENV == "production",
        samesite="strict",
        path="/",
    )
    return user


@router.post("/auth/register", status_code=201)
def register(credentials: Credentials, response: Response) -> User:
    if not settings.ALLOW_REGISTRATION:
        raise HTTPException(403, "Account registration is closed.")
    user = User(secrets.token_hex(16), credentials.username)
    encoded = hash_password(credentials.password)
    try:
        with workspace_store().connect() as db:
            db.execute(
                "INSERT INTO users VALUES (?, ?, ?)",
                (user.id, user.username, encoded),
            )
    except sqlite3.IntegrityError as exc:
        raise HTTPException(409, "Account could not be registered.") from exc
    return sign_in(response, user)


@router.post("/auth/login")
def login(credentials: Credentials, response: Response) -> User:
    with workspace_store().connect() as db:
        row = db.execute(
            "SELECT * FROM users WHERE username = ?", (credentials.username,)
        ).fetchone()
    if not verify_password(credentials.password, row["password_hash"] if row else None):
        raise HTTPException(401, "Invalid username or password.")
    return sign_in(response, User(row["id"], row["username"]))


@router.post("/auth/logout")
def logout(
    response: Response,
    token: Annotated[str | None, Cookie(alias=SESSION_COOKIE)] = None,
) -> dict:
    if token:
        with workspace_store().connect() as db:
            db.execute(
                "DELETE FROM sessions WHERE token_digest = ?", (token_digest(token),)
            )
    response.delete_cookie(
        SESSION_COOKIE,
        path="/",
        secure=settings.APP_ENV == "production",
        httponly=True,
        samesite="strict",
    )
    return {"status": "signed_out"}


@router.get("/auth/session")
def session(user: CurrentUser) -> User:
    return user


@router.get("/workspace/documents")
def documents(user: WorkspaceReader) -> list[dict]:
    return workspace_store().catalog(user.id)


@router.get("/workspace/exchanges")
def exchanges(user: WorkspaceReader) -> list[dict]:
    store = workspace_store()
    available = store.document_ids(user.id)
    return [
        {
            **exchange,
            "unavailable_document_ids": sorted(
                set(exchange.get("input", {}).get("document_ids") or []) - available
            ),
        }
        for exchange in store.exchanges(user.id)
    ]


@router.get("/workspace/documents/{document_id}")
def document_metadata(document_id: str, user: WorkspaceReader) -> dict:
    require_document(user, document_id)
    return next(
        document
        for document in workspace_store().catalog(user.id)
        if document["document_id"] == document_id
    )


@router.get("/auth/options")
def onboarding_options() -> dict[str, bool]:
    return {"registration_open": settings.ALLOW_REGISTRATION}
