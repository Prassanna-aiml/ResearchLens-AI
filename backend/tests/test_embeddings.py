import numpy as np
import pytest

from app.models.chunk import (
    ChunkingResult,
    DocumentChunk,
)
from app.retrieval.embeddings import EmbeddingService


@pytest.fixture(scope="module")
def embedding_service():
    return EmbeddingService()


def test_embedding_dimension(embedding_service):
    vector = embedding_service.embed_query(
        "ResearchLens AI processes scientific papers."
    )

    assert len(vector) == 384


def test_batch_embedding(embedding_service):
    vectors = embedding_service.encode_texts(
        [
            "Machine learning research.",
            "Deep learning research.",
            "Natural language processing.",
        ]
    )

    assert len(vectors) == 3

    assert all(len(vector) == 384 for vector in vectors)


def test_normalized_embeddings(embedding_service):
    vector = embedding_service.embed_query("Transformer neural networks.")

    assert np.isclose(
        np.linalg.norm(vector),
        1.0,
        atol=1e-5,
    )


def test_semantic_similarity(embedding_service):
    vectors = embedding_service.encode_texts(
        [
            "Transformers use self-attention mechanisms.",
            "Attention mechanisms are central to Transformer models.",
            "Cricket is played with a bat and ball.",
        ]
    )

    related = np.dot(vectors[0], vectors[1])
    unrelated = np.dot(vectors[0], vectors[2])

    assert related > unrelated


def test_empty_batch(embedding_service):
    assert embedding_service.encode_texts([]) == []


def test_empty_query(embedding_service):
    with pytest.raises(ValueError):
        embedding_service.embed_query("   ")


def test_finite_embeddings(embedding_service):
    vector = embedding_service.embed_query("Scientific research and experiments.")

    assert np.isfinite(vector).all()


def test_document_embedding(embedding_service):
    text = "Transformers use attention."

    chunk = DocumentChunk(
        chunk_id="test-chunk",
        document_id="test-document",
        filename="research.pdf",
        page_number=1,
        chunk_index=0,
        text=text,
        token_count=5,
        character_count=len(text),
        start_token=0,
        end_token=5,
    )

    chunking_result = ChunkingResult(
        document_id="test-document",
        filename="research.pdf",
        total_chunks=1,
        chunk_size=220,
        chunk_overlap=40,
        chunks=[chunk],
    )

    result = embedding_service.embed_document(chunking_result)

    assert result.total_embeddings == 1
    assert result.embedding_dimension == 384

    embedded_chunk = result.embeddings[0]

    assert embedded_chunk.chunk_id == chunk.chunk_id
    assert embedded_chunk.page_number == 1
    assert embedded_chunk.text == text
    assert len(embedded_chunk.embedding) == 384


def test_oversized_text(embedding_service):
    text = "research " * 1000

    with pytest.raises(ValueError):
        embedding_service.embed_query(text)
