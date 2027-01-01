"""Password authentication and revocable, server-side sessions."""

import hashlib
import re
import secrets
import time
from dataclasses import dataclass
from typing import Annotated

from fastapi import Cookie, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.core.config import settings
from app.workspace.store import workspace_store

SESSION_COOKIE = "researchlens_session"
_SCRYPT_N = 2**16
_SCRYPT_R = 8
_SCRYPT_P = 2
_MAX_MEMORY = 96 * 1024 * 1024


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=12, max_length=128, repr=False)

    @field_validator("username")
    @classmethod
    def canonical_username(cls, value: str) -> str:
        value = value.lower()
        if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{2,63}", value):
            raise ValueError("Use letters, numbers, dots, underscores or hyphens.")
        return value


@dataclass(frozen=True)
class User:
    id: str
    username: str


def password_digest(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(
        password.encode(),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        maxmem=_MAX_MEMORY,
    )


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    return f"scrypt-v1:{salt.hex()}:{password_digest(password, salt).hex()}"


def verify_password(password: str, encoded: str | None) -> bool:
    if encoded is None:
        password_digest(password, bytes(16))
        return False
    version, salt, digest = encoded.split(":")
    return version == "scrypt-v1" and secrets.compare_digest(
        password_digest(password, bytes.fromhex(salt)), bytes.fromhex(digest)
    )


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_session(user_id: str) -> str:
    token = secrets.token_urlsafe(32)
    now = int(time.time())
    with workspace_store().connect() as db:
        db.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
        db.execute(
            "INSERT INTO sessions VALUES (?, ?, ?)",
            (token_digest(token), user_id, now + settings.SESSION_TTL_SECONDS),
        )
    return token


def authenticated_user(
    token: Annotated[str | None, Cookie(alias=SESSION_COOKIE)] = None,
) -> User:
    if token is None or not re.fullmatch(r"[a-zA-Z0-9_-]{43}", token):
        raise HTTPException(401, "Sign in to access your workspace.")
    with workspace_store().connect() as db:
        row = db.execute(
            """SELECT users.id, users.username FROM sessions
               JOIN users ON users.id = sessions.user_id
               WHERE token_digest = ? AND expires_at > ?""",
            (token_digest(token), int(time.time())),
        ).fetchone()
    if row is None:
        raise HTTPException(401, "Your session has expired. Sign in again.")
    return User(row["id"], row["username"])


CurrentUser = Annotated[User, Depends(authenticated_user)]


def require_document(user: User, document_id: str) -> None:
    if document_id not in workspace_store().document_ids(user.id):
        raise HTTPException(404, "Research document not found.")


def scope_request(user: User, request):
    allowed = workspace_store().document_ids(user.id)
    ids = request.document_ids
    if ids and not set(ids).issubset(allowed):
        raise HTTPException(404, "A selected research document was not found.")
    if not allowed:
        raise HTTPException(422, "Upload or import a research document first.")
    return request.model_copy(update={"document_ids": ids or sorted(allowed)})
