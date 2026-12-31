from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.models.visual import VisualType
from app.services.visual_indexing_service import (
    VisualIndexingService,
)

DOCUMENT_ID = "a" * 64
FILENAME = "research.pdf"
FILE_BYTES = b"synthetic-test-input"


@pytest.fixture
def pipeline():
    parsed = SimpleNamespace(
        document_id=DOCUMENT_ID,
        filename=FILENAME,
    )

    asset = SimpleNamespace(
        asset_id="b" * 64,
        visual_type=VisualType.FIGURE,
    )

    representation = SimpleNamespace(
        representation_id="c" * 64,
        asset=asset,
    )

    manifest = SimpleNamespace(
        document_id=DOCUMENT_ID,
        filename=FILENAME,
        total_assets=1,
        total_image_bytes=1024,
        visuals=[
            SimpleNamespace(asset=asset),
        ],
    )

    representations = SimpleNamespace(
        document_id=DOCUMENT_ID,
        filename=FILENAME,
        total_assets=1,
        total_representations=1,
        representations=[representation],
    )

    embeddings = SimpleNamespace(
        document_id=DOCUMENT_ID,
        filename=FILENAME,
        total_assets=1,
        total_embeddings=1,
        embedding_dimension=384,
        embeddings=[representation],
    )

    indexing = SimpleNamespace(
        document_id=DOCUMENT_ID,
        filename=FILENAME,
        total_assets=1,
        total_indexed=1,
        stale_points_removed=0,
        collection_name="test_visuals",
        embedding_dimension=384,
        status="indexed",
    )

    ingestion_service = Mock()
    ingestion_service.ingest.return_value = (
        manifest,
        1.0,
    )

    representation_builder = Mock()
    representation_builder.build.return_value = (
        representations
    )

    embedding_service = Mock()
    embedding_service.embed.return_value = embeddings

    vector_store = Mock()
    vector_store.index_document.return_value = indexing

    service = VisualIndexingService(
        ingestion_service=ingestion_service,
        representation_builder=representation_builder,
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    return SimpleNamespace(
        parsed=parsed,
        manifest=manifest,
        representations=representations,
        embeddings=embeddings,
        indexing=indexing,
        service=service,
        ingestion=ingestion_service.ingest,
        representation=representation_builder.build,
        embedding=embedding_service.embed,
        index=vector_store.index_document,
    )


def run_pipeline(pipeline):
    return pipeline.service.index_document(
        FILE_BYTES,
        pipeline.parsed,
    )


def test_successful_pipeline(pipeline):
    result = run_pipeline(pipeline)

    assert result.status == "indexed"
    assert result.total_assets == 1
    assert result.total_figures == 1
    assert result.total_representations == 1
    assert result.total_embeddings == 1
    assert result.total_indexed == 1
    assert result.embedding_dimension == 384


def test_parsed_document_reused(pipeline):
    run_pipeline(pipeline)

    pipeline.ingestion.assert_called_once_with(
        file_bytes=FILE_BYTES,
        document_id=DOCUMENT_ID,
        filename=FILENAME,
        parsed_document=pipeline.parsed,
    )


def test_outputs_forwarded_between_stages(pipeline):
    run_pipeline(pipeline)

    pipeline.representation.assert_called_once_with(
        pipeline.manifest
    )

    pipeline.embedding.assert_called_once_with(
        pipeline.representations
    )

    pipeline.index.assert_called_once_with(
        pipeline.embeddings
    )


@pytest.mark.parametrize(
    ("method", "stage", "completed"),
    [
        ("ingestion", "extraction", (0, 0, 0)),
        ("representation", "representation", (1, 0, 0)),
        ("embedding", "embedding", (1, 1, 0)),
        ("index", "indexing", (1, 1, 1)),
    ],
)
def test_stage_failure(
    pipeline,
    method,
    stage,
    completed,
):
    getattr(pipeline, method).side_effect = RuntimeError(
        "Private internal error"
    )

    result = run_pipeline(pipeline)

    assert result.status == "failed"
    assert result.failed_stage == stage

    assert (
        result.total_assets,
        result.total_representations,
        result.total_embeddings,
    ) == completed

    assert result.total_indexed == 0

    assert "Private" not in result.error_message


@pytest.mark.parametrize(
    ("failed_method", "later_methods"),
    [
        (
            "ingestion",
            ["representation", "embedding", "index"],
        ),
        (
            "representation",
            ["embedding", "index"],
        ),
        (
            "embedding",
            ["index"],
        ),
    ],
)
def test_failure_prevents_later_stages(
    pipeline,
    failed_method,
    later_methods,
):
    getattr(
        pipeline,
        failed_method,
    ).side_effect = RuntimeError("Failure")

    result = run_pipeline(pipeline)

    assert result.status == "failed"

    for name in later_methods:
        getattr(pipeline, name).assert_not_called()


def test_retry_after_indexing_failure(pipeline):
    pipeline.index.side_effect = [
        RuntimeError("Temporary database failure"),
        pipeline.indexing,
    ]

    first = run_pipeline(pipeline)
    second = run_pipeline(pipeline)

    assert first.status == "failed"
    assert first.failed_stage == "indexing"

    assert second.status == "indexed"
    assert second.total_indexed == 1

    assert pipeline.index.call_count == 2


def test_empty_visual_result_reconciled(pipeline):
    pipeline.manifest.total_assets = 0
    pipeline.manifest.total_image_bytes = 0
    pipeline.manifest.visuals = []

    pipeline.representations.total_assets = 0
    pipeline.representations.total_representations = 0
    pipeline.representations.representations = []

    pipeline.embeddings.total_assets = 0
    pipeline.embeddings.total_embeddings = 0
    pipeline.embeddings.embeddings = []

    pipeline.indexing.total_assets = 0
    pipeline.indexing.total_indexed = 0
    pipeline.indexing.stale_points_removed = 3

    result = run_pipeline(pipeline)

    assert result.status == "no_visuals"
    assert result.total_indexed == 0
    assert result.stale_points_removed == 3

    pipeline.index.assert_called_once_with(
        pipeline.embeddings
    )


@pytest.mark.parametrize(
    ("component", "field", "value", "stage"),
    [
        (
            "manifest",
            "document_id",
            "wrong",
            "extraction",
        ),
        (
            "manifest",
            "filename",
            "wrong.pdf",
            "extraction",
        ),
        (
            "representations",
            "document_id",
            "wrong",
            "representation",
        ),
        (
            "representations",
            "total_assets",
            2,
            "representation",
        ),
        (
            "embeddings",
            "total_embeddings",
            2,
            "embedding",
        ),
        (
            "embeddings",
            "filename",
            "wrong.pdf",
            "embedding",
        ),
        (
            "indexing",
            "total_indexed",
            0,
            "indexing",
        ),
        (
            "indexing",
            "embedding_dimension",
            768,
            "indexing",
        ),
        (
            "indexing",
            "status",
            "failed",
            "indexing",
        ),
    ],
)
def test_stage_identity_validation(
    pipeline,
    component,
    field,
    value,
    stage,
):
    setattr(
        getattr(pipeline, component),
        field,
        value,
    )

    result = run_pipeline(pipeline)

    assert result.status == "failed"
    assert result.failed_stage == stage


def test_stage_timings(pipeline):
    result = run_pipeline(pipeline)

    assert result.extraction_time_ms >= 0
    assert result.representation_time_ms >= 0
    assert result.embedding_time_ms >= 0
    assert result.indexing_time_ms >= 0
    assert result.total_time_ms >= 0


def test_lazy_dependency_initialization():
    service = VisualIndexingService()

    assert service.ingestion_service is None
    assert service.representation_builder is None
    assert service.embedding_service is None
    assert service.vector_store is None
