from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from app.core.config import settings
from app.retrieval.cross_encoder import CrossEncoderService


@pytest.fixture
def service():
    return CrossEncoderService(device="cpu")


@pytest.fixture
def mock_model():
    model = Mock()
    model.predict.return_value = np.array([8.5, -3.2])
    return model


def test_default_model(service):
    assert service.model_name == settings.RERANKER_MODEL


def test_default_batch_size(service):
    assert service.batch_size == settings.RERANKER_BATCH_SIZE


def test_default_max_length(service):
    assert service.max_length == settings.RERANKER_MAX_LENGTH


def test_custom_configuration():
    service = CrossEncoderService(
        model_name="custom-model",
        device="cpu",
        batch_size=4,
        max_length=256,
    )

    assert service.model_name == "custom-model"
    assert service.batch_size == 4
    assert service.max_length == 256


@pytest.mark.parametrize("name", ["", " ", "\t"])
def test_invalid_model_name(name):
    with pytest.raises(ValueError):
        CrossEncoderService(
            model_name=name,
            device="cpu",
        )


@pytest.mark.parametrize("batch_size", [0, -1, -8])
def test_invalid_batch_size(batch_size):
    with pytest.raises(ValueError):
        CrossEncoderService(
            device="cpu",
            batch_size=batch_size,
        )


@pytest.mark.parametrize("max_length", [0, -1, -512])
def test_invalid_max_length(max_length):
    with pytest.raises(ValueError):
        CrossEncoderService(
            device="cpu",
            max_length=max_length,
        )


@pytest.mark.parametrize("device", ["cpu", "CPU", " cpu "])
def test_cpu_device(device):
    assert CrossEncoderService.resolve_device(device) == "cpu"


@pytest.mark.parametrize("device", ["gpu", "tpu", "", "unknown"])
def test_invalid_device(device):
    with pytest.raises(ValueError):
        CrossEncoderService.resolve_device(device)


def test_auto_selects_cuda():
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.backends.mps.is_available", return_value=True),
    ):
        assert CrossEncoderService.resolve_device("auto") == "cuda"


def test_auto_selects_mps():
    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("torch.backends.mps.is_available", return_value=True),
    ):
        assert CrossEncoderService.resolve_device("auto") == "mps"


def test_auto_selects_cpu():
    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("torch.backends.mps.is_available", return_value=False),
    ):
        assert CrossEncoderService.resolve_device("auto") == "cpu"


def test_unavailable_cuda():
    with (
        patch("torch.cuda.is_available", return_value=False),
        pytest.raises(ValueError, match="CUDA"),
    ):
        CrossEncoderService.resolve_device("cuda")


def test_unavailable_mps():
    with (
        patch("torch.backends.mps.is_available", return_value=False),
        pytest.raises(ValueError, match="MPS"),
    ):
        CrossEncoderService.resolve_device("mps")


def test_lazy_initialization(service):
    assert service._model is None


def test_model_loaded_once(service, mock_model):
    with patch(
        "app.retrieval.cross_encoder.CrossEncoder",
        return_value=mock_model,
    ) as constructor:
        first = service.get_model()
        second = service.get_model()

        assert first is second
        constructor.assert_called_once()


def test_model_constructor_arguments(service, mock_model):
    with patch(
        "app.retrieval.cross_encoder.CrossEncoder",
        return_value=mock_model,
    ) as constructor:
        service.get_model()

        constructor.assert_called_once_with(
            service.model_name,
            device="cpu",
            max_length=service.max_length,
            trust_remote_code=False,
        )


def test_concurrent_model_initialization(service, mock_model):
    with patch(
        "app.retrieval.cross_encoder.CrossEncoder",
        return_value=mock_model,
    ) as constructor:
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [
                executor.submit(service.get_model)
                for _ in range(8)
            ]

            models = [future.result() for future in futures]

        assert all(model is mock_model for model in models)
        constructor.assert_called_once()


def test_empty_passages_do_not_load_model(service):
    assert service.score("Explain attention.", []) == []
    assert service._model is None


@pytest.mark.parametrize("query", ["", " ", "\n"])
def test_empty_query(service, query):
    with pytest.raises(ValueError, match="Query"):
        service.score(query, ["Research evidence."])


@pytest.mark.parametrize("passage", ["", " ", "\n"])
def test_empty_passage(service, passage):
    with pytest.raises(ValueError, match="Passages"):
        service.score("Explain attention.", [passage])


def test_valid_scores(service, mock_model):
    service._model = mock_model

    scores = service.score(
        "Explain attention.",
        ["Relevant passage", "Unrelated passage"],
    )

    assert scores == pytest.approx([8.5, -3.2])
    assert all(isinstance(score, float) for score in scores)


def test_pair_construction(service, mock_model):
    service._model = mock_model

    service.score(
        "  Explain attention.  ",
        ["Passage A", "Passage B"],
    )

    args, kwargs = mock_model.predict.call_args

    assert args[0] == [
        ("Explain attention.", "Passage A"),
        ("Explain attention.", "Passage B"),
    ]

    assert kwargs["batch_size"] == service.batch_size
    assert kwargs["show_progress_bar"] is False
    assert kwargs["convert_to_numpy"] is True
    assert isinstance(
        kwargs["activation_fn"],
        torch.nn.Identity,
    )


def test_negative_logits_preserved(service, mock_model):
    service._model = mock_model
    mock_model.predict.return_value = np.array([-8.0, -12.0])

    assert service.score(
        "Query",
        ["A", "B"],
    ) == [-8.0, -12.0]


def test_single_passage(service, mock_model):
    service._model = mock_model
    mock_model.predict.return_value = np.array([3.5])

    assert service.score("Query", ["A"]) == [3.5]


@pytest.mark.parametrize(
    "scores",
    [
        np.array([]),
        np.array([1.0]),
        np.array([1.0, 2.0, 3.0]),
        np.array([[1.0], [2.0]]),
    ],
)
def test_invalid_score_shape(service, mock_model, scores):
    service._model = mock_model
    mock_model.predict.return_value = scores

    with pytest.raises(ValueError, match="shape"):
        service.score("Query", ["A", "B"])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_scores(service, mock_model, value):
    service._model = mock_model
    mock_model.predict.return_value = np.array([1.0, value])

    with pytest.raises(ValueError, match="non-finite"):
        service.score("Query", ["A", "B"])


def test_model_loading_failure(service):
    with (
        patch(
            "app.retrieval.cross_encoder.CrossEncoder",
            side_effect=RuntimeError("Model unavailable"),
        ),
        pytest.raises(RuntimeError, match="Model unavailable"),
    ):
        service.get_model()

    assert service._model is None


def test_inference_failure(service, mock_model):
    service._model = mock_model
    mock_model.predict.side_effect = RuntimeError(
        "Inference failed"
    )

    with pytest.raises(RuntimeError, match="Inference failed"):
        service.score("Query", ["A", "B"])


def test_repeated_inference_reuses_model(service, mock_model):
    with patch(
        "app.retrieval.cross_encoder.CrossEncoder",
        return_value=mock_model,
    ) as constructor:
        service.score("First query", ["A", "B"])
        service.score("Second query", ["C", "D"])

        constructor.assert_called_once()
        assert mock_model.predict.call_count == 2
