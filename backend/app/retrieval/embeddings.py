from functools import lru_cache
from threading import Lock

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from app.core.config import settings
from app.models.chunk import ChunkingResult
from app.models.embedding import (
    EmbeddedChunk,
    EmbeddingResult,
)

_model_lock = Lock()
_inference_lock = Lock()


def resolve_device() -> str:
    configured_device = settings.EMBEDDING_DEVICE

    if configured_device != "auto":
        return configured_device

    if torch.cuda.is_available():
        return "cuda"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


@lru_cache(maxsize=1)
def get_embedding_model():
    model = SentenceTransformer(
        settings.EMBEDDING_MODEL,
        device=resolve_device(),
    )

    actual_dimension = model.get_sentence_embedding_dimension()

    if actual_dimension != settings.EMBEDDING_DIMENSION:
        raise ValueError(
            "Embedding model dimension does not match application configuration."
        )

    return model


class EmbeddingService:
    def __init__(self, model=None):
        if model is not None:
            self.model = model
        else:
            with _model_lock:
                self.model = get_embedding_model()

        self.dimension = settings.EMBEDDING_DIMENSION

    def encode_texts(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("Cannot generate embeddings for empty text.")

        max_length = self.model.max_seq_length

        for text in texts:
            encoded = self.model.tokenizer(
                text,
                add_special_tokens=True,
                truncation=False,
                verbose=False,
            )

            if len(encoded["input_ids"]) > max_length:
                raise ValueError(
                    "Text exceeds the embedding model's maximum sequence length."
                )

        with _inference_lock:
            vectors = self.model.encode(
                texts,
                batch_size=settings.EMBEDDING_BATCH_SIZE,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )

        vectors = np.asarray(
            vectors,
            dtype=np.float32,
        )

        expected_shape = (
            len(texts),
            self.dimension,
        )

        if vectors.shape != expected_shape:
            raise ValueError(f"Unexpected embedding shape: {vectors.shape}")

        if not np.isfinite(vectors).all():
            raise ValueError("Embedding contains invalid values.")

        return vectors.tolist()

    def embed_query(
        self,
        query: str,
    ) -> list[float]:
        return self.encode_texts([query])[0]

    def embed_document(
        self,
        chunking_result: ChunkingResult,
    ) -> EmbeddingResult:
        chunks = chunking_result.chunks

        texts = [chunk.text for chunk in chunks]

        vectors = self.encode_texts(texts)

        embedded_chunks = [
            EmbeddedChunk(
                **chunk.model_dump(),
                embedding=vector,
            )
            for chunk, vector in zip(
                chunks,
                vectors,
                strict=True,
            )
        ]

        return EmbeddingResult(
            document_id=chunking_result.document_id,
            filename=chunking_result.filename,
            model_name=settings.EMBEDDING_MODEL,
            embedding_dimension=self.dimension,
            total_embeddings=len(embedded_chunks),
            embeddings=embedded_chunks,
        )
