from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == ("Welcome to ResearchLens AI")


def test_health_endpoint():
    response = client.get("/api/v1/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["service"] == "ResearchLens AI"
    assert data["version"] == "0.1.0"


def test_swagger_documentation():
    response = client.get("/docs")

    assert response.status_code == 200


def test_invalid_endpoint():
    response = client.get("/invalid-endpoint")

    assert response.status_code == 404
