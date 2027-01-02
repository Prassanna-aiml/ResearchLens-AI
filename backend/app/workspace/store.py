"""Durable workspace catalog for a single backend on a local volume."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from app.core.config import settings

SCHEMA_VERSION = 2

SCHEMA_V1 = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_digest TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_expiry ON sessions(expires_at);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    content_digest TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('pending', 'ready', 'failed')),
    metadata TEXT,
    arxiv_id TEXT,
    UNIQUE(owner_id, content_digest)
);
CREATE INDEX IF NOT EXISTS documents_owner_status ON documents(owner_id, status);
CREATE TABLE IF NOT EXISTS exchanges (
    sequence INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    owner_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS exchanges_owner_sequence ON exchanges(owner_id, sequence);
"""

SCHEMA_V2 = """
CREATE TABLE IF NOT EXISTS document_deletions (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    completed INTEGER NOT NULL DEFAULT 0 CHECK(completed IN (0, 1))
);
CREATE INDEX IF NOT EXISTS pending_document_deletions
    ON document_deletions(owner_id) WHERE completed = 0;
"""


class DocumentCleanupPending(ValueError):
    """The previous copy of this paper is still being removed."""


class WorkspaceStore:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection
        finally:
            connection.close()

    def migrate(self) -> None:
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path.touch(mode=0o600, exist_ok=True)
        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise RuntimeError("Workspace database requires a newer application.")
            if version == 0:
                connection.executescript(
                    "BEGIN IMMEDIATE;\n"
                    + SCHEMA_V1
                    + SCHEMA_V2
                    + "\nPRAGMA user_version = 2;\nCOMMIT;"
                )
            if version == 1:
                connection.executescript(
                    "BEGIN IMMEDIATE;\n"
                    + SCHEMA_V2
                    + "\nPRAGMA user_version = 2;\nCOMMIT;"
                )

    def reserve(self, owner: str, digest: str) -> tuple[str, dict | None]:
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO documents(id, owner_id, content_digest, status)
                   VALUES (?, ?, ?, 'pending')
                   ON CONFLICT(owner_id, content_digest) DO NOTHING""",
                (uuid4().hex + uuid4().hex, owner, digest),
            )
            row = connection.execute(
                """SELECT documents.id, status, metadata, document_deletions.id AS deletion
                   FROM documents LEFT JOIN document_deletions USING (id)
                   WHERE documents.owner_id = ? AND content_digest = ?""",
                (owner, digest),
            ).fetchone()
            if row["deletion"] is not None:
                raise DocumentCleanupPending
            saved = json.loads(row["metadata"]) if row["status"] == "ready" else None
            if saved is None:
                connection.execute(
                    "UPDATE documents SET status = 'pending' WHERE id = ?", (row["id"],)
                )
            return row["id"], saved

    def finish(self, document_id: str, payload: dict, arxiv_id: str | None) -> None:
        with self.connect() as connection:
            connection.execute(
                """UPDATE documents SET status = 'ready', metadata = ?,
                   arxiv_id = COALESCE(?, arxiv_id) WHERE id = ?""",
                (json.dumps(payload), arxiv_id, document_id),
            )

    def fail(self, document_id: str) -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE documents SET status = 'failed' WHERE id = ?",
                (document_id,),
            )

    def catalog(self, owner: str) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT metadata, arxiv_id FROM documents
                   WHERE owner_id = ? AND status = 'ready'
                   AND NOT EXISTS (SELECT 1 FROM document_deletions WHERE id = documents.id)
                   ORDER BY rowid DESC""",
                (owner,),
            ).fetchall()
        return [
            {**json.loads(row["metadata"]), "arxivId": row["arxiv_id"]} for row in rows
        ]

    def document_ids(self, owner: str) -> set[str]:
        with self.connect() as connection:
            return {
                row["id"]
                for row in connection.execute(
                    """SELECT id FROM documents WHERE owner_id = ? AND status = 'ready'
                       AND NOT EXISTS (SELECT 1 FROM document_deletions WHERE id = documents.id)""",
                    (owner,),
                )
            }

    def begin_deletion(self, owner: str, document_id: str) -> int | None:
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO document_deletions(id, owner_id)
                   SELECT id, owner_id FROM documents
                   WHERE id = ? AND owner_id = ? AND id <> content_digest
                   ON CONFLICT(id) DO NOTHING""",
                (document_id, owner),
            )
            row = connection.execute(
                "SELECT completed FROM document_deletions WHERE id = ? AND owner_id = ?",
                (document_id, owner),
            ).fetchone()
            return row["completed"] if row else None

    def pending_deletions(self) -> list[tuple[str, str]]:
        with self.connect() as connection:
            return [
                (row["owner_id"], row["id"])
                for row in connection.execute(
                    """SELECT deletion.owner_id, deletion.id
                       FROM document_deletions AS deletion JOIN documents USING (id)
                       WHERE deletion.completed = 0 AND deletion.owner_id = documents.owner_id
                       AND documents.id <> content_digest ORDER BY deletion.rowid"""
                )
            ]

    def finish_deletion(self, owner: str, document_id: str) -> None:
        with self.connect() as connection:
            connection.execute(
                "DELETE FROM documents WHERE id = ? AND owner_id = ?",
                (document_id, owner),
            )
            connection.execute(
                "UPDATE document_deletions SET completed = 1 WHERE id = ? AND owner_id = ?",
                (document_id, owner),
            )

    def save_exchange(self, owner: str, payload: dict) -> None:
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO exchanges(id, owner_id, payload) VALUES (?, ?, ?)",
                (payload["id"], owner, json.dumps(payload)),
            )

    def exchanges(self, owner: str) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT payload FROM exchanges WHERE owner_id = ? ORDER BY sequence DESC LIMIT 100",
                (owner,),
            ).fetchall()
        return [json.loads(row["payload"]) for row in rows]


def workspace_store() -> WorkspaceStore:
    return WorkspaceStore(settings.WORKSPACE_DB)
