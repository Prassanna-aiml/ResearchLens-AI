import pytest

from app.core.config import settings
from app.main import app
from tests.workspace_client import WorkspaceClient

pytestmark = pytest.mark.usefixtures("signed_in_fixture")


def test_pdf_reader_supports_full_file_and_byte_ranges(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path)
    document_id = "a" * 64
    content = b"%PDF-1.7\nReader fixture"
    (tmp_path / f"{document_id}.pdf").write_bytes(content)
    client = WorkspaceClient(app)
    path = f"/api/v1/documents/{document_id}/pdf"

    response = client.get(path)
    assert response.status_code == 200
    assert response.content == content
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["cache-control"] == "private, no-store"

    partial = client.get(path, headers={"Range": "bytes=0-4"})
    assert partial.status_code == 206
    assert partial.content == b"%PDF-"


def test_pdf_reader_rejects_invalid_ids_missing_files_and_links(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path)
    document_id = "b" * 64
    client = WorkspaceClient(app)
    path = f"/api/v1/documents/{document_id}/pdf"

    assert client.get("/api/v1/documents/invalid/pdf").status_code == 422
    assert client.get(path).status_code == 404
    (tmp_path / f"{document_id}.pdf").symlink_to(__file__)
    assert client.get(path).status_code == 404
