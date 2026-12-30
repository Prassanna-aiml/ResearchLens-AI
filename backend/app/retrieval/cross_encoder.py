from threading import Lock

import numpy as np
import torch
from sentence_transformers import CrossEncoder

from app.core.config import settings


class CrossEncoderService:
    """Local neural relevance scoring service."""

    def __init__(
        self,
        model_name: str = settings.RERANKER_MODEL,
        device: str = settings.RERANKER_DEVICE,
        batch_size: int = settings.RERANKER_BATCH_SIZE,
        max_length: int = settings.RERANKER_MAX_LENGTH,
    ):
        if not model_name.strip():
            raise ValueError("Model name cannot be empty.")

        if batch_size < 1:
            raise ValueError(
                "Batch size must be positive."
            )

        if max_length < 1:
            raise ValueError(
                "Maximum sequence length must be positive."
            )

        self.model_name = model_name
        self.device = self.resolve_device(device)
        self.batch_size = batch_size
        self.max_length = max_length

        self._model: CrossEncoder | None = None

        self._model_lock = Lock()
        self._inference_lock = Lock()

    @staticmethod
    def resolve_device(device: str) -> str:
        """Select a supported execution device."""

        device = device.strip().lower()

        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"

            if torch.backends.mps.is_available():
                return "mps"

            return "cpu"

        if device not in {"cpu", "cuda", "mps"}:
            raise ValueError(
                f"Unsupported reranker device: {device}"
            )

        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is not available.")

        if (
            device == "mps"
            and not torch.backends.mps.is_available()
        ):
            raise ValueError("MPS is not available.")

        return device

    def get_model(self) -> CrossEncoder:
        """Load the model once per service instance."""

        with self._model_lock:
            if self._model is None:
                self._model = CrossEncoder(
                    self.model_name,
                    device=self.device,
                    max_length=self.max_length,
                    trust_remote_code=False,
                )

            return self._model

    def score(
        self,
        query: str,
        passages: list[str],
    ) -> list[float]:
        """Return raw relevance logits for query-passage pairs."""

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        if not passages:
            return []

        if any(not passage.strip() for passage in passages):
            raise ValueError(
                "Passages cannot contain empty text."
            )

        pairs = [
            (query, passage)
            for passage in passages
        ]

        model = self.get_model()

        with self._inference_lock:
            scores = model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
                activation_fn=torch.nn.Identity(),
                convert_to_numpy=True,
            )

        scores = np.asarray(
            scores,
            dtype=np.float64,
        )

        if scores.shape != (len(passages),):
            raise ValueError(
                "Unexpected cross-encoder score shape: "
                f"{scores.shape}"
            )

        if not np.isfinite(scores).all():
            raise ValueError(
                "Cross-encoder returned non-finite scores."
            )

        return scores.tolist()
