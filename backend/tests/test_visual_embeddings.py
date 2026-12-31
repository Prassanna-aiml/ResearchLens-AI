from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from app.core.config import settings
from app.models.visual_retrieval import (
    VisualRepresentationResult,
)
from app.multimodal.visual_embeddings import (
    VisualEmbeddingService,
)


@pytest.fixture
def representation_result(visual_child_factory):
    representations = [
        visual_child_factory(
            segment_index=index,
            text=f"Scientific segment {index}",
        ).representation
        for index in range(3)
    ]

    return VisualRepresentationResult(
        document_id=representations[0].asset.document_id,
        filename=representations[0].asset.filename,
        total_assets=1,
        total_representations=3,
        max_tokens=220,
        representations=representations,
    )


@pytest.fixture
def embedding_backend():
    backend = Mock()
    backend.dimension = 384

    backend.encode_texts.side_effect = (
        lambda texts: [
            [1.0] + [0.0] * 383
            for _ in texts
        ]
    )

    return backend


def test_dependency_injection(embedding_backend):
    service = VisualEmbeddingService(
        embedding_service=embedding_backend
    )

    assert service.embedding_service is embedding_backend


def test_default_dependency_created():
    with patch(
        "app.multimodal.visual_embeddings.EmbeddingService"
    ) as constructor:
        service = VisualEmbeddingService()

        constructor.assert_called_once_with()

        assert service.embedding_service is (
            constructor.return_value
        )


def test_embedding_success(
    representation_result,
    embedding_backend,
):
    result = VisualEmbeddingService(
        embedding_backend
    ).embed(representation_result)

    assert result.total_embeddings == 3
    assert result.total_assets == 1
    assert result.embedding_dimension == 384
    assert result.model_name == settings.EMBEDDING_MODEL

    assert result.document_id == (
        representation_result.document_id
    )

    assert result.filename == (
        representation_result.filename
    )

    assert result.max_tokens == (
        representation_result.max_tokens
    )

    assert all(
        len(item.embedding) == 384
        for item in result.embeddings
    )


def test_single_ordered_batch(
    representation_result,
    embedding_backend,
):
    VisualEmbeddingService(
        embedding_backend
    ).embed(representation_result)

    embedding_backend.encode_texts.assert_called_once_with([
        item.text
        for item in representation_result.representations
    ])


def test_representation_metadata_preserved(
    representation_result,
    embedding_backend,
):
    result = VisualEmbeddingService(
        embedding_backend
    ).embed(representation_result)

    for original, embedded in zip(
        representation_result.representations,
        result.embeddings,
        strict=True,
    ):
        assert original.model_dump() == (
            embedded.model_dump(
                exclude={"embedding"}
            )
        )


def test_vectors_assigned_in_correct_order(
    representation_result,
    embedding_backend,
):
    vectors = [
        [float(index)] + [0.0] * 383
        for index in range(1, 4)
    ]

    embedding_backend.encode_texts.side_effect = None
    embedding_backend.encode_texts.return_value = vectors

    result = VisualEmbeddingService(
        embedding_backend
    ).embed(representation_result)

    assert [
        item.embedding for item in result.embeddings
    ] == vectors


def test_empty_representation_result(
    embedding_backend,
):
    representations = VisualRepresentationResult(
        document_id="d" * 64,
        filename="research.pdf",
        total_assets=0,
        total_representations=0,
        max_tokens=220,
    )

    result = VisualEmbeddingService(
        embedding_backend
    ).embed(representations)

    assert result.total_embeddings == 0
    assert result.total_assets == 0
    assert result.embeddings == []

    embedding_backend.encode_texts.assert_called_once_with([])


@pytest.mark.parametrize("count", [0, 1, 2, 4])
def test_embedding_count_mismatch(
    representation_result,
    embedding_backend,
    count,
):
    embedding_backend.encode_texts.side_effect = None

    embedding_backend.encode_texts.return_value = [
        [0.0] * 384 for _ in range(count)
    ]

    with pytest.raises(
        ValueError,
        match="Visual embedding count mismatch",
    ):
        VisualEmbeddingService(
            embedding_backend
        ).embed(representation_result)


@pytest.mark.parametrize("dimension", [1, 383, 385])
def test_invalid_embedding_dimension(
    representation_result,
    embedding_backend,
    dimension,
):
    embedding_backend.encode_texts.side_effect = None

    embedding_backend.encode_texts.return_value = [
        [0.0] * dimension for _ in range(3)
    ]

    with pytest.raises(
        ValidationError,
        match="Visual embedding dimension mismatch",
    ):
        VisualEmbeddingService(
            embedding_backend
        ).embed(representation_result)


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_nonfinite_embedding_rejected(
    representation_result,
    embedding_backend,
    invalid_value,
):
    embedding_backend.encode_texts.side_effect = None

    embedding_backend.encode_texts.return_value = [
        [invalid_value] + [0.0] * 383
        for _ in range(3)
    ]

    with pytest.raises(
        ValidationError,
        match="Visual embedding contains invalid values",
    ):
        VisualEmbeddingService(
            embedding_backend
        ).embed(representation_result)


def test_embedding_backend_failure_propagates(
    representation_result,
    embedding_backend,
):
    embedding_backend.encode_texts.side_effect = (
        RuntimeError("Inference failed")
    )

    with pytest.raises(
        RuntimeError,
        match="Inference failed",
    ):
        VisualEmbeddingService(
            embedding_backend
        ).embed(representation_result)


def test_input_not_mutated(
    representation_result,
    embedding_backend,
):
    original = representation_result.model_dump()

    VisualEmbeddingService(
        embedding_backend
    ).embed(representation_result)

    assert representation_result.model_dump() == original
