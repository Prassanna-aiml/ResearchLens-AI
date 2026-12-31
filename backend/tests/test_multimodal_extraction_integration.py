import hashlib
from pathlib import Path

import pymupdf
import pytest

from app.models.visual import VisualType
from app.multimodal.asset_store import VisualAssetStore
from app.multimodal.ingestion_service import (
    MultimodalIngestionService,
)

PAPER_PATH = (
    Path(__file__).resolve().parents[1]
    / "storage"
    / "uploads"
    / (
        "bdfaa68d8984f0dc02beaca527b76f207"
        "d99b666d31d1da728ee0728182df697.pdf"
    )
)


@pytest.fixture(scope="module")
def paper_bytes():
    if not PAPER_PATH.is_file():
        pytest.skip("Transformer reference PDF unavailable")

    return PAPER_PATH.read_bytes()


@pytest.fixture(scope="module")
def extracted_paper(paper_bytes, tmp_path_factory):
    root = tmp_path_factory.mktemp("scientific_visuals")

    store = VisualAssetStore(root_dir=root)
    service = MultimodalIngestionService(store=store)

    document_id = hashlib.sha256(
        paper_bytes
    ).hexdigest()

    manifest, elapsed = service.ingest(
        file_bytes=paper_bytes,
        document_id=document_id,
        filename="transformer.pdf",
    )

    return manifest, store, elapsed


def test_expected_scientific_visual_count(
    extracted_paper,
):
    manifest, _, elapsed = extracted_paper

    assert manifest.total_assets == 9
    assert len(manifest.visuals) == 9
    assert manifest.total_image_bytes > 0
    assert elapsed >= 0


def test_expected_figure_and_table_counts(
    extracted_paper,
):
    manifest, _, _ = extracted_paper

    figures = [
        item for item in manifest.visuals
        if item.asset.visual_type == VisualType.FIGURE
    ]

    tables = [
        item for item in manifest.visuals
        if item.asset.visual_type == VisualType.TABLE
    ]

    assert len(figures) == 5
    assert len(tables) == 4


def test_expected_figure_pages(extracted_paper):
    manifest, _, _ = extracted_paper

    pages = sorted(
        item.asset.page_number
        for item in manifest.visuals
        if item.asset.visual_type == VisualType.FIGURE
    )

    assert pages == [3, 4, 13, 14, 15]


def test_expected_table_pages(extracted_paper):
    manifest, _, _ = extracted_paper

    pages = sorted(
        item.asset.page_number
        for item in manifest.visuals
        if item.asset.visual_type == VisualType.TABLE
    )

    assert pages == [6, 8, 9, 10]


def test_visual_identity_and_uniqueness(
    extracted_paper,
):
    manifest, _, _ = extracted_paper

    ids = [
        item.asset.asset_id
        for item in manifest.visuals
    ]

    assert len(ids) == len(set(ids))

    for item in manifest.visuals:
        asset = item.asset

        assert asset.document_id == manifest.document_id
        assert asset.filename == manifest.filename
        assert len(asset.asset_id) == 64


def test_caption_association(extracted_paper):
    manifest, _, _ = extracted_paper

    for item in manifest.visuals:
        assert item.asset.label.strip()
        assert item.asset.caption.strip()


def test_section_association(extracted_paper):
    manifest, _, _ = extracted_paper

    for item in manifest.visuals:
        section = item.asset.section

        assert section is not None
        assert section.title.strip()
        assert section.path[-1] == section.title


def test_table_structure_preservation(
    extracted_paper,
):
    manifest, _, _ = extracted_paper

    for item in manifest.visuals:
        if item.asset.visual_type == VisualType.TABLE:
            structure = item.table_structure

            assert structure is not None
            assert structure.row_count > 0
            assert structure.column_count > 0
            assert structure.region_text.strip()
        else:
            assert item.table_structure is None


def test_visual_image_integrity(extracted_paper):
    manifest, store, _ = extracted_paper

    total_bytes = 0

    for item in manifest.visuals:
        asset = item.asset

        image = store.load_image(
            manifest.document_id,
            asset.asset_id,
        )

        assert image.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(image) == asset.size_bytes

        assert hashlib.sha256(image).hexdigest() == (
            asset.content_sha256
        )

        pixmap = pymupdf.Pixmap(image)

        assert pixmap.width == asset.width_pixels
        assert pixmap.height == asset.height_pixels

        total_bytes += len(image)

    assert total_bytes == manifest.total_image_bytes


def test_manifest_persistence(extracted_paper):
    manifest, store, _ = extracted_paper

    loaded = store.load_manifest(
        manifest.document_id
    )

    assert loaded == manifest


def test_repeat_ingestion_is_deterministic(
    extracted_paper,
    paper_bytes,
):
    original, store, _ = extracted_paper

    service = MultimodalIngestionService(store=store)

    repeated, _ = service.ingest(
        file_bytes=paper_bytes,
        document_id=original.document_id,
        filename=original.filename,
    )

    assert repeated == original


def test_text_only_pdf_has_no_visuals(tmp_path):
    with pymupdf.open() as document:
        page = document.new_page()

        page.insert_text(
            (72, 72),
            "A text-only research document.",
        )

        data = document.tobytes()

    document_id = hashlib.sha256(data).hexdigest()

    store = VisualAssetStore(
        root_dir=tmp_path / "visuals"
    )

    service = MultimodalIngestionService(store=store)

    manifest, elapsed = service.ingest(
        file_bytes=data,
        document_id=document_id,
        filename="text-only.pdf",
    )

    assert manifest.total_assets == 0
    assert manifest.total_image_bytes == 0
    assert manifest.visuals == []
    assert elapsed >= 0

    assert store.load_manifest(document_id) == manifest
