from unittest.mock import Mock

import pytest

from app.services import llm_service
from app.services.llm_service import (
    LLMGenerationError,
    LLMService,
)


@pytest.fixture
def mock_gemini_client(monkeypatch):
    client = Mock()

    response = Mock()
    response.text = "Research-grounded answer [1]."

    response.usage_metadata.prompt_token_count = 100
    response.usage_metadata.candidates_token_count = 25
    response.usage_metadata.total_token_count = 125

    client.models.generate_content.return_value = response

    monkeypatch.setattr(
        llm_service,
        "create_gemini_client",
        lambda: client,
    )

    return client


def test_successful_generation(mock_gemini_client):
    result = LLMService().generate(
        prompt="Explain attention.",
        system_instruction="Use research evidence.",
    )

    assert result.text == "Research-grounded answer [1]."

    mock_gemini_client.models.generate_content.assert_called_once()


def test_generation_token_usage(mock_gemini_client):
    result = LLMService().generate(
        prompt="Explain attention.",
        system_instruction="Use evidence.",
    )

    assert result.usage.input_tokens == 100
    assert result.usage.output_tokens == 25
    assert result.usage.total_tokens == 125


def test_generation_latency(mock_gemini_client):
    result = LLMService().generate(
        prompt="Explain attention.",
        system_instruction="Use evidence.",
    )

    assert result.generation_time_ms >= 0


def test_empty_prompt():
    with pytest.raises(ValueError):
        LLMService().generate(
            prompt=" ",
            system_instruction="Use evidence.",
        )


def test_empty_llm_response(mock_gemini_client):
    response = mock_gemini_client.models.generate_content.return_value

    response.text = ""

    with pytest.raises(LLMGenerationError):
        LLMService().generate(
            prompt="Explain attention.",
            system_instruction="Use evidence.",
        )

    mock_gemini_client.close.assert_called_once()


def test_client_closed_after_generation(mock_gemini_client):
    LLMService().generate(
        prompt="Explain attention.",
        system_instruction="Use evidence.",
    )

    mock_gemini_client.close.assert_called_once()


def test_missing_usage_metadata(mock_gemini_client):
    response = mock_gemini_client.models.generate_content.return_value

    response.usage_metadata = None

    result = LLMService().generate(
        prompt="Explain attention.",
        system_instruction="Use evidence.",
    )

    assert result.usage.total_tokens == 0


def test_client_closed_on_failure(mock_gemini_client):
    mock_gemini_client.models.generate_content.side_effect = RuntimeError(
        "Simulated generation failure."
    )

    with pytest.raises(RuntimeError):
        LLMService().generate(
            prompt="Explain attention.",
            system_instruction="Use evidence.",
        )

    mock_gemini_client.close.assert_called_once()
