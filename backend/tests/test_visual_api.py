from hashlib import sha256

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.api.routes.visuals import get_visual_asset_store
from app.main import app
from app.models.visual import (
    BoundingBox,
    VisualAsset,
    VisualExtractionMethod,
    VisualType,
)
from app.models.visual_manifest import StoredVisual
from app.multimodal.asset_store import (
    VisualAssetStore,
    VisualStorageItem,
)

DOCUMENT_ID = "a" * 64
ASSET_ID = "b" * 64
UNKNOWN_ID = "c" * 64

BASE_URL = "/api/v1/documents"


@pytest.fixture
def visual_environment(tmp_path):
    store = VisualAssetStore(
        root_dir=tmp_path / "visuals",
    )

    with pymupdf.open() as document:
        page = document.new_page(
            width=200,
            height=120,
        )

        page.draw_rect(
            pymupdf.Rect(20, 20, 180, 100),
            color=(0, 0, 0),
            width=2,
        )

        page.insert_text(
            (35, 60),
            "Research Figure",
            fontsize=12,
        )

        pixmap = page.get_pixmap(
            alpha=False,
        )

        image_bytes = pixmap.tobytes("png")

        width = pixmap.width
        height = pixmap.height

    asset = VisualAsset(
        asset_id=ASSET_ID,
        document_id=DOCUMENT_ID,
        filename="research.pdf",
        page_number=1,
        visual_type=VisualType.FIGURE,
        label="Figure 1",
        caption="Synthetic scientific figure.",
        bbox=BoundingBox(
            x0=0,
            y0=0,
            x1=200,
            y1=120,
        ),
        extraction_method=(
            VisualExtractionMethod.VECTOR_REGION
        ),
        relative_path=(
            f"{DOCUMENT_ID}/{ASSET_ID}.png"
        ),
        mime_type="image/png",
        width_pixels=width,
        height_pixels=height,
        size_bytes=len(image_bytes),
        content_sha256=sha256(
            image_bytes
        ).hexdigest(),
    )

    item = VisualStorageItem(
        visual=StoredVisual(asset=asset),
        image_bytes=image_bytes,
    )

    manifest = store.save_document(
        DOCUMENT_ID,
        "research.pdf",
        [item],
    )

    app.dependency_overrides[
        get_visual_asset_store
    ] = lambda: store

    try:
        with TestClient(app) as client:
            yield {
                "client": client,
                "store": store,
                "asset": asset,
                "manifest": manifest,
                "image_bytes": image_bytes,
            }

    finally:
        app.dependency_overrides.pop(
            get_visual_asset_store,
            None,
        )


def manifest_url(document_id=DOCUMENT_ID):
    return f"{BASE_URL}/{document_id}/visuals"


def image_url(
    document_id=DOCUMENT_ID,
    asset_id=ASSET_ID,
):
    return (
        f"{BASE_URL}/{document_id}/visuals/"
        f"{asset_id}"
    )


def test_manifest_endpoint(visual_environment):
    client = visual_environment["client"]

    response = client.get(manifest_url())

    assert response.status_code == 200

    data = response.json()

    assert data["document_id"] == DOCUMENT_ID
    assert data["total_assets"] == 1

    asset = data["visuals"][0]["asset"]

    assert asset["asset_id"] == ASSET_ID
    assert asset["label"] == "Figure 1"
    assert asset["page_number"] == 1


def test_original_png_served(visual_environment):
    client = visual_environment["client"]

    response = client.get(image_url())

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"

    assert (
        response.content
        == visual_environment["image_bytes"]
    )


def test_image_checksum_preserved(
    visual_environment,
):
    client = visual_environment["client"]
    asset = visual_environment["asset"]

    response = client.get(image_url())

    assert (
        sha256(response.content).hexdigest()
        == asset.content_sha256
    )


def test_image_security_headers(
    visual_environment,
):
    client = visual_environment["client"]

    response = client.get(image_url())

    assert (
        response.headers["x-content-type-options"]
        == "nosniff"
    )

    assert "private" in response.headers["cache-control"]


def test_unknown_document(visual_environment):
    client = visual_environment["client"]

    response = client.get(
        manifest_url(UNKNOWN_ID)
    )

    assert response.status_code == 404


def test_unknown_asset(visual_environment):
    client = visual_environment["client"]

    response = client.get(
        image_url(asset_id=UNKNOWN_ID)
    )

    assert response.status_code == 404


def test_document_scope_isolation(
    visual_environment,
):
    client = visual_environment["client"]

    response = client.get(
        image_url(
            document_id=UNKNOWN_ID,
            asset_id=ASSET_ID,
        )
    )

    assert response.status_code == 404


@pytest.mark.parametrize(
    "identifier",
    [
        "invalid",
        "a" * 63,
        "a" * 65,
        "g" * 64,
        "A" * 64,
    ],
)
def test_invalid_document_identifier(
    visual_environment,
    identifier,
):
    client = visual_environment["client"]

    response = client.get(
        manifest_url(identifier)
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "identifier",
    [
        "invalid",
        "b" * 63,
        "b" * 65,
        "z" * 64,
    ],
)
def test_invalid_asset_identifier(
    visual_environment,
    identifier,
):
    client = visual_environment["client"]

    response = client.get(
        image_url(asset_id=identifier)
    )

    assert response.status_code == 422


def test_empty_visual_manifest(
    visual_environment,
):
    client = visual_environment["client"]
    store = visual_environment["store"]

    store.save_document(
        UNKNOWN_ID,
        "empty-visuals.pdf",
        [],
    )

    response = client.get(
        manifest_url(UNKNOWN_ID)
    )

    assert response.status_code == 200
    assert response.json()["total_assets"] == 0
    assert response.json()["visuals"] == []


def test_corrupted_image_rejected(
    visual_environment,
):
    client = visual_environment["client"]
    store = visual_environment["store"]

    path = store.image_path(
        DOCUMENT_ID,
        ASSET_ID,
    )

    path.write_bytes(b"Corrupted image")

    response = client.get(image_url())

    assert response.status_code == 503
    assert str(path) not in response.text


def test_missing_image_rejected(
    visual_environment,
):
    client = visual_environment["client"]
    store = visual_environment["store"]

    path = store.image_path(
        DOCUMENT_ID,
        ASSET_ID,
    )

    path.unlink()

    response = client.get(image_url())

    assert response.status_code == 503


def test_corrupted_manifest_rejected(
    visual_environment,
):
    client = visual_environment["client"]
    store = visual_environment["store"]

    path = store.manifest_path(DOCUMENT_ID)

    path.write_text("Invalid JSON")

    response = client.get(manifest_url())

    assert response.status_code == 503
    assert str(path) not in response.text


def test_manifest_excludes_image_bytes(
    visual_environment,
):
    client = visual_environment["client"]

    response = client.get(manifest_url())

    assert response.status_code == 200
    data = response.json()

    def assert_no_image_payload(value):
        if isinstance(value, dict):
            assert "image_bytes" not in value

            for nested_value in value.values():
                assert_no_image_payload(nested_value)

        elif isinstance(value, list):
            for item in value:
                assert_no_image_payload(item)

    assert_no_image_payload(data)

    assert data["total_image_bytes"] == len(
        visual_environment["image_bytes"]
    )

    assert data == visual_environment[
        "manifest"
    ].model_dump(mode="json")


def test_visual_openapi_registration(
    visual_environment,
):
    client = visual_environment["client"]

    paths = client.get(
        "/openapi.json"
    ).json()["paths"]

    manifest_path = (
        "/api/v1/documents/"
        "{document_id}/visuals"
    )

    image_path = (
        "/api/v1/documents/"
        "{document_id}/visuals/{asset_id}"
    )

    assert manifest_path in paths
    assert image_path in paths

    content = paths[image_path]["get"][
        "responses"
    ]["200"]["content"]

    assert "image/png" in content
