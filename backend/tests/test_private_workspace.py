import pymupdf

from app.core.config import settings
from app.main import app
from app.workspace.store import workspace_store
from tests.workspace_client import WorkspaceClient


def pdf_content():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "The transformer relies on attention mechanisms.")
        return pdf.tobytes()


def test_private_workspace_survives_restart_and_scopes_retrieval(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "middleware_stack", None)
    monkeypatch.setattr(settings, "WORKSPACE_DB", tmp_path / "workspace.sqlite3")
    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(settings, "QDRANT_PATH", tmp_path / "qdrant")
    base = "/api/v1"
    credentials = {"username": "alice", "password": "a local test passphrase"}
    with WorkspaceClient(app) as alice, WorkspaceClient(app) as bob:
        assert alice.get(f"{base}/workspace/documents").status_code == 401
        assert (
            alice.post(
                f"{base}/auth/register",
                json=credentials,
                headers={"X-ResearchLens-Request": "cross-site"},
            ).status_code
            == 403
        )
        response = alice.post(f"{base}/auth/register", json=credentials)
        assert response.status_code == 201
        assert "HttpOnly" in response.headers["set-cookie"]
        assert "SameSite=strict" in response.headers["set-cookie"]
        assert (
            bob.post(
                f"{base}/auth/register", json={**credentials, "username": "bob"}
            ).status_code
            == 201
        )

        upload_url = f"{base}/documents/upload?include_visuals=false"
        pdf = pdf_content()
        files = {"file": ("attention.pdf", pdf, "application/pdf")}
        response = alice.post(upload_url, files=files)
        assert response.status_code == 200, response.text
        document = response.json()["document_id"]
        assert alice.post(upload_url, files=files).json()["duplicate"] is True
        assert bob.get(f"{base}/workspace/documents").json() == []
        assert bob.get(f"{base}/documents/{document}/pdf").status_code == 404
        assert bob.get(f"{base}/documents/{document}/visuals").status_code == 404
        other = bob.post(upload_url, files=files).json()
        assert other["document_id"] != document
        assert not other["duplicate"]

        for path in (
            "/search/semantic",
            "/rag/ask",
            "/rag/multimodal/ask",
            "/agent/ask",
        ):
            response = bob.post(
                f"{base}{path}", json={"query": "attention", "document_ids": [document]}
            )
            assert response.status_code == 404, (path, response.text)
        assert (
            bob.post(
                f"{base}/research/compare",
                json={
                    "query": "Compare attention",
                    "document_ids": [document, other["document_id"]],
                },
            ).status_code
            == 404
        )
        ranked = bob.post(f"{base}/search/semantic", json={"query": "attention"})
        assert ranked.status_code == 200
        assert {hit["document_id"] for hit in ranked.json()["results"]} == {
            other["document_id"]
        }
        abstention = alice.post(
            f"{base}/rag/ask",
            json={
                "query": "Does this paper prove perpetual motion?",
                "score_threshold": 1,
            },
        )
        assert abstention.status_code == 200
        assert abstention.json()["status"] == "insufficient_evidence"
        assert (
            alice.get(f"{base}/workspace/exchanges").json()[0]["id"]
            == abstention.json()["exchange_id"]
        )
        assert bob.get(f"{base}/workspace/exchanges").json() == []
        oversized = bob.post(f"{base}/search/semantic", content=b"x" * 65537)
        assert oversized.status_code == 413
        persisted_cookies = dict(alice.cookies)

    with WorkspaceClient(app, cookies=persisted_cookies) as restarted:
        assert restarted.get(f"{base}/auth/session").json()["username"] == "alice"
        assert (
            restarted.get(f"{base}/workspace/documents").json()[0]["document_id"]
            == document
        )
        partial = restarted.get(
            f"{base}/documents/{document}/pdf", headers={"Range": "bytes=0-4"}
        )
        assert partial.status_code == 206
        assert partial.content == b"%PDF-"
        assert (
            restarted.get(f"{base}/workspace/exchanges").json()[0]["id"]
            == abstention.json()["exchange_id"]
        )
        assert restarted.post(f"{base}/auth/logout").status_code == 200
        assert restarted.get(f"{base}/auth/session").status_code == 401
        assert (
            restarted.post(
                f"{base}/auth/login",
                json={
                    **credentials,
                    "password": "an incorrect password",
                },
            ).status_code
            == 401
        )
        assert restarted.post(f"{base}/auth/login", json=credentials).status_code == 200
        assert restarted.get(f"{base}/auth/session").status_code == 200

        with workspace_store().connect() as db:
            db.execute("UPDATE sessions SET expires_at = 0")
        assert restarted.get(f"{base}/auth/session").status_code == 401
