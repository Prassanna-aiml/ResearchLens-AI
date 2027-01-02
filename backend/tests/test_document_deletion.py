import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from app.core.config import settings
from app.core.qdrant import get_qdrant_client
from app.main import app
from app.multimodal.visual_vector_store import VISUAL_COLLECTION_NAME
from app.retrieval.vector_store import VectorStore
from app.workspace import deletion
from app.workspace.auth import SESSION_COOKIE, create_session
from app.workspace.store import SCHEMA_V1, DocumentCleanupPending, WorkspaceStore
from qdrant_client import models

from tests.workspace_client import WorkspaceClient

API = "/api/v1"
OWNER = "alice"
OTHER = "bob"


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "middleware_stack", None)
    monkeypatch.setattr(settings, "WORKSPACE_DB", tmp_path / "workspace.sqlite3")
    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(settings, "QDRANT_PATH", tmp_path / "vectors")
    get_qdrant_client.cache_clear()
    store = WorkspaceStore(settings.WORKSPACE_DB)
    # Start from the previous release's on-disk schema.
    with sqlite3.connect(store.path) as connection:
        connection.executescript(SCHEMA_V1 + "PRAGMA user_version = 1;")
    store.migrate()
    with store.connect() as db:
        db.executemany(
            "INSERT INTO users VALUES (?, ?, ?)",
            [(OWNER, OWNER, "fixture"), (OTHER, OTHER, "fixture")],
        )
    yield store
    if get_qdrant_client.cache_info().currsize:
        get_qdrant_client().close()
        get_qdrant_client.cache_clear()


def seed_document(store, owner, digest):
    document_id, _ = store.reserve(owner, digest)
    store.finish(
        document_id, {"document_id": document_id, "filename": "same.pdf"}, None
    )
    uploads = settings.UPLOAD_DIR
    uploads.mkdir(exist_ok=True)
    (uploads / f"{document_id}.pdf").write_bytes(b"%PDF-fixture")
    (uploads / f".{document_id}-interrupted.tmp").write_bytes(b"temporary PDF")
    visuals = uploads.parent / "visuals" / document_id
    visuals.mkdir(parents=True)
    (visuals / "manifest.json").write_text("{}")
    (visuals / "figure.png").write_bytes(b"figure")
    for collection in (settings.QDRANT_COLLECTION, VISUAL_COLLECTION_NAME):
        vectors = VectorStore(collection_name=collection)
        vectors.ensure_collection()
        vectors.client.upsert(
            collection_name=collection,
            points=[
                models.PointStruct(
                    id=vectors.generate_point_id(document_id),
                    vector=[1.0] * vectors.dimension,
                    payload={"document_id": document_id, "filename": "same.pdf"},
                )
            ],
        )
    return document_id


def matching_counts(document_id):
    return [
        VectorStore(collection_name=collection).count_document_points(document_id)
        for collection in (settings.QDRANT_COLLECTION, VISUAL_COLLECTION_NAME)
    ]


def signed_in(owner=OWNER):
    return WorkspaceClient(app, cookies={SESSION_COOKIE: create_session(owner)})


def test_owned_deletion_preserves_same_content_other_accounts_and_history(workspace):
    document_id = seed_document(workspace, OWNER, "digest")
    unrelated = seed_document(workspace, OWNER, "other")
    other_copy = seed_document(workspace, OTHER, "digest")
    legacy = "a" * 64
    with workspace.connect() as db:
        db.execute(
            "INSERT INTO documents VALUES (?, ?, ?, 'failed', NULL, NULL)",
            (legacy, OWNER, legacy),
        )
    workspace.save_exchange(
        OWNER,
        {
            "id": "history",
            "input": {"document_ids": [document_id, unrelated]},
            "answer": {"excerpt": "Saved evidence."},
        },
    )
    owner, other, anonymous = signed_in(), signed_in(OTHER), WorkspaceClient(app)
    path = f"{API}/documents/{document_id}"
    assert matching_counts(document_id) == [1, 1]
    assert anonymous.delete(path).status_code == 401
    assert other.delete(path).status_code == 404
    assert (
        owner.delete(path, headers={"X-ResearchLens-Request": "other"}).status_code
        == 403
    )
    assert owner.delete(f"{API}/documents/%2e%2e%5csecret").status_code == 422
    assert owner.delete(f"{API}/documents/{legacy}").status_code == 404
    assert owner.get(f"{path}/pdf").status_code == 200
    assert owner.delete(path).json() == {"status": "deleted"}
    assert owner.delete(path).json() == {"status": "deleted"}
    assert other.delete(path).status_code == 404
    assert owner.get(f"{path}/pdf").status_code == 404
    assert owner.get(f"{path}/visuals").status_code == 404
    assert owner.get(f"{API}/workspace/documents/{document_id}").status_code == 404
    assert not list(settings.UPLOAD_DIR.glob(f"*{document_id}*"))
    assert not (settings.UPLOAD_DIR.parent / "visuals" / document_id).exists()
    assert matching_counts(document_id) == [0, 0]
    assert matching_counts(unrelated) == matching_counts(other_copy) == [1, 1]
    assert owner.get(f"{API}/documents/{unrelated}/pdf").status_code == 200
    assert other.get(f"{API}/documents/{other_copy}/pdf").status_code == 200
    record = owner.get(f"{API}/workspace/exchanges").json()[0]
    assert record["answer"]["excerpt"] == "Saved evidence."
    assert record["unavailable_document_ids"] == [document_id]
    assert other.get(f"{API}/workspace/exchanges").json() == []
    replacement, saved = workspace.reserve(OWNER, "digest")
    assert replacement != document_id and saved is None


@pytest.mark.parametrize(
    "failure", ["sqlite_intent", "visual_vectors", "filesystem", "sqlite_finish"]
)
def test_cleanup_failure_is_recoverable(workspace, monkeypatch, failure):
    document_id = seed_document(workspace, OWNER, "digest")
    owner = signed_in()
    path = f"{API}/documents/{document_id}"

    def fail(*args, **kwargs):
        raise OSError("injected failure")

    with monkeypatch.context() as patch:
        if failure == "sqlite_intent":
            patch.setattr(WorkspaceStore, "begin_deletion", fail)
        elif failure == "visual_vectors":
            original = VectorStore.delete_document_points

            def only_text(store, identifier):
                if store.collection_name == VISUAL_COLLECTION_NAME:
                    fail()
                original(store, identifier)

            patch.setattr(VectorStore, "delete_document_points", only_text)
        elif failure == "filesystem":
            patch.setattr(deletion.shutil, "rmtree", fail)
        else:
            patch.setattr(WorkspaceStore, "finish_deletion", fail)
        response = owner.delete(path)
        if failure == "sqlite_intent":
            assert response.status_code == 500
            assert matching_counts(document_id) == [1, 1]
            assert owner.get(f"{path}/pdf").status_code == 200
        else:
            assert response.status_code == 202
            assert owner.get(f"{path}/pdf").status_code == 404
            assert owner.get(f"{API}/workspace/documents").json() == []
            assert workspace.pending_deletions() == [(OWNER, document_id)]
            with pytest.raises(DocumentCleanupPending):
                workspace.reserve(OWNER, "digest")
            for endpoint in (
                "/search/semantic",
                "/rag/ask",
                "/rag/multimodal/ask",
                "/agent/ask",
            ):
                assert (
                    owner.post(
                        API + endpoint,
                        json={"query": "fixture", "document_ids": [document_id]},
                    ).status_code
                    == 404
                )
    assert owner.delete(path).json() == {"status": "deleted"}
    assert matching_counts(document_id) == [0, 0]


def test_restart_recovers_tombstone_and_leaves_symlink_target_intact(
    workspace, tmp_path, monkeypatch
):
    document_id = seed_document(workspace, OWNER, "digest")
    assert workspace.begin_deletion(OWNER, document_id) == 0
    visual_dir = settings.UPLOAD_DIR.parent / "visuals" / document_id
    sentinel = tmp_path / "unrelated"
    sentinel.write_text("preserve")
    (visual_dir / "outside").symlink_to(sentinel)
    recovered = Event()
    finish = WorkspaceStore.finish_deletion

    def notify(*args):
        finish(*args)
        recovered.set()

    monkeypatch.setattr(WorkspaceStore, "finish_deletion", notify)
    with signed_in() as restarted:
        assert restarted.get(f"{API}/ready").status_code == 200
        assert recovered.wait(10)
        assert restarted.get(f"{API}/workspace/documents").json() == []
        assert matching_counts(document_id) == [0, 0]
        assert sentinel.read_text() == "preserve"


def test_active_document_read_finishes_before_delete(workspace, monkeypatch):
    document_id = seed_document(workspace, OWNER, "digest")
    owner = signed_in()
    entered, release, delete_attempted = Event(), Event(), Event()
    from app.api.routes import documents

    require = documents.require_document

    def wait_in_reader(*args):
        require(*args)
        entered.set()
        assert release.wait(10)

    original_lock = deletion.workspace_lock

    # Observe the writer dependency attempting the lease while the reader holds it.
    def announce(owner_id, *, write):
        if write:
            delete_attempted.set()
        return original_lock(owner_id, write=write)

    monkeypatch.setattr(documents, "require_document", wait_in_reader)
    monkeypatch.setattr("app.workspace.locking.workspace_lock", announce)
    path = f"{API}/documents/{document_id}"
    with ThreadPoolExecutor() as pool:
        reader = pool.submit(owner.get, f"{path}/pdf")
        try:
            assert entered.wait(10)
            writer = pool.submit(owner.delete, path)
            assert delete_attempted.wait(10)
            assert workspace.pending_deletions() == []
        finally:
            release.set()
        assert reader.result(timeout=10).status_code == 200
        assert writer.result(timeout=10).json() == {"status": "deleted"}
