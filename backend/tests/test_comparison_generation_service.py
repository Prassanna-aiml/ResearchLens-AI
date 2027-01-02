import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from google.genai import types

from app.comparison.generation_models import (
    ComparisonGenerationResult,
    GeneratedComparison,
)
from app.comparison.generation_prompt import (
    ComparisonPromptError,
)
from app.comparison.generation_service import (
    ComparisonGenerationError,
    ComparisonGenerationService,
)
from app.core.config import settings
from app.models.comparison import ComparisonRequest

PAPER_A = "a" * 64
PAPER_B = "b" * 64


@pytest.fixture
def generated_data():
    return {
        "comparisons": [
            {
                "dimension": "architecture",
                "findings": [
                    {
                        "document_id": PAPER_A,
                        "status": "supported",
                        "finding": "Multi-head attention.",
                        "source_ids": [1],
                    },
                    {
                        "document_id": PAPER_B,
                        "status": "supported",
                        "finding": "Factorized attention.",
                        "source_ids": [2],
                    },
                ],
                "comparability": "comparable",
                "synthesis": "Different attention mechanisms.",
                "source_ids": [1, 2],
                "limitations": [],
            }
        ],
        "summary": "A comparison of attention mechanisms.",
        "limitations": [],
    }


@pytest.fixture
def response(generated_data):
    return SimpleNamespace(
        text=json.dumps(generated_data),
        candidates=[
            SimpleNamespace(
                finish_reason=types.FinishReason.STOP,
            )
        ],
        usage_metadata=SimpleNamespace(
            prompt_token_count=1000,
            candidates_token_count=300,
            total_token_count=1300,
        ),
    )


@pytest.fixture
def request_data():
    return ComparisonRequest(
        query="Compare attention mechanisms.",
        document_ids=[PAPER_A, PAPER_B],
        dimensions=["architecture"],
    )


@pytest.fixture
def context_data():
    return Mock()


@pytest.fixture
def prompt_builder():
    builder = Mock()

    builder.build_prompt.return_value = '{"question":"Compare attention mechanisms."}'

    builder.build_system_instruction.return_value = "Use only supplied evidence."

    return builder


@pytest.fixture
def client(response):
    client = Mock()

    client.models.generate_content.return_value = response

    return client


@pytest.fixture
def client_factory(client):
    return Mock(return_value=client)


@pytest.fixture
def service(client_factory, prompt_builder):
    return ComparisonGenerationService(
        client_factory=client_factory,
        prompt_builder=prompt_builder,
        model="test-model",
    )


def test_default_configuration():
    service = ComparisonGenerationService()

    assert service.model == settings.GEMINI_MODEL
    assert service.max_output_tokens == 8192
    assert callable(service.client_factory)
    assert service.prompt_builder is not None


def test_custom_output_budget():
    service = ComparisonGenerationService(
        max_output_tokens=4096,
    )

    assert service.max_output_tokens == 4096


@pytest.mark.parametrize(
    "budget",
    [0, -1, 32769, True, 1.5, "8192", None],
)
def test_invalid_output_budget(budget):
    with pytest.raises(
        ValueError,
        match="output-token budget",
    ):
        ComparisonGenerationService(
            max_output_tokens=budget,
        )


@pytest.mark.parametrize(
    "budget",
    [1, 32768],
)
def test_output_budget_boundaries(budget):
    service = ComparisonGenerationService(
        max_output_tokens=budget,
    )

    assert service.max_output_tokens == budget


@pytest.mark.parametrize(
    "model",
    ["", " ", "\n\t"],
)
def test_invalid_model(model):
    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        ComparisonGenerationService(model=model)


def test_model_normalization():
    service = ComparisonGenerationService(
        model="  test-model  ",
    )

    assert service.model == "test-model"


def test_create_client(monkeypatch):
    constructor = Mock()

    monkeypatch.setattr(
        "app.core.gemini.genai.Client",
        constructor,
    )

    result = ComparisonGenerationService.create_client()

    assert result is constructor.return_value

    constructor.assert_called_once()

    kwargs = constructor.call_args.kwargs

    assert kwargs["api_key"] == settings.GEMINI_API_KEY

    assert kwargs["http_options"].timeout == settings.GEMINI_TIMEOUT_MS


def test_build_config(service):
    config = service.build_config()

    assert config.system_instruction == "Use only supplied evidence."

    assert config.temperature == settings.GEMINI_TEMPERATURE

    assert config.max_output_tokens == 8192

    assert config.response_mime_type == "application/json"

    assert config.response_schema is not None

    assert set(config.response_schema.properties) == {
        "comparisons",
        "summary",
        "limitations",
    }


def test_successful_generation(
    service,
    request_data,
    context_data,
):
    result = service.generate(
        request_data,
        context_data,
    )

    assert isinstance(
        result,
        ComparisonGenerationResult,
    )

    assert result.model == "test-model"

    assert result.generation_time_ms >= 0

    assert len(result.generated.comparisons) == 1

    assert result.usage.input_tokens == 1000
    assert result.usage.output_tokens == 300
    assert result.usage.total_tokens == 1300


def test_generation_call_arguments(
    service,
    client,
    request_data,
    context_data,
    prompt_builder,
):
    service.generate(
        request_data,
        context_data,
    )

    client.models.generate_content.assert_called_once()

    kwargs = client.models.generate_content.call_args.kwargs

    assert kwargs["model"] == "test-model"

    assert kwargs["contents"] == prompt_builder.build_prompt.return_value

    assert kwargs["config"].response_mime_type == "application/json"


def test_prompt_builder_called(
    service,
    request_data,
    context_data,
    prompt_builder,
):
    service.generate(
        request_data,
        context_data,
    )

    prompt_builder.build_prompt.assert_called_once_with(
        request_data,
        context_data,
    )

    prompt_builder.build_system_instruction.assert_called_once()


def test_client_created_once(
    service,
    client_factory,
    request_data,
    context_data,
):
    service.generate(
        request_data,
        context_data,
    )

    client_factory.assert_called_once_with()


def test_client_closed_after_success(
    service,
    client,
    request_data,
    context_data,
):
    service.generate(
        request_data,
        context_data,
    )

    client.close.assert_called_once_with()


def test_prompt_failure_prevents_api_call(
    service,
    client_factory,
    prompt_builder,
    request_data,
    context_data,
):
    prompt_builder.build_prompt.side_effect = ComparisonPromptError("Invalid context.")

    with pytest.raises(ComparisonPromptError):
        service.generate(
            request_data,
            context_data,
        )

    client_factory.assert_not_called()


def test_provider_exception_propagates(
    service,
    client,
    request_data,
    context_data,
):
    error = RuntimeError("Provider unavailable.")

    client.models.generate_content.side_effect = error

    with pytest.raises(RuntimeError) as captured:
        service.generate(
            request_data,
            context_data,
        )

    assert captured.value is error

    client.close.assert_called_once_with()


def test_client_creation_failure(
    service,
    client_factory,
    request_data,
    context_data,
):
    client_factory.side_effect = RuntimeError("Client initialization failed.")

    with pytest.raises(
        RuntimeError,
        match="initialization failed",
    ):
        service.generate(
            request_data,
            context_data,
        )


def test_parse_valid_response(response):
    generated = ComparisonGenerationService.parse_response(response)

    assert isinstance(generated, GeneratedComparison)


@pytest.mark.parametrize(
    "text",
    [None, "", " ", "\n\t", 123],
)
def test_empty_response(response, text):
    response.text = text

    with pytest.raises(
        ComparisonGenerationError,
        match="empty comparison",
    ):
        ComparisonGenerationService.parse_response(response)


@pytest.mark.parametrize(
    "text",
    [
        "{invalid",
        "not JSON",
        "[]",
        "{}",
        "null",
        "```json\n{}\n```",
    ],
)
def test_invalid_json_response(response, text):
    response.text = text

    with pytest.raises(
        ComparisonGenerationError,
        match="invalid structured comparison",
    ):
        ComparisonGenerationService.parse_response(response)


def test_invalid_response_schema(
    response,
    generated_data,
):
    invalid = deepcopy(generated_data)

    invalid["comparisons"][0]["findings"][0]["source_ids"] = ["1"]

    response.text = json.dumps(invalid)

    with pytest.raises(
        ComparisonGenerationError,
        match="invalid structured comparison",
    ):
        ComparisonGenerationService.parse_response(response)


def test_backend_metadata_rejected(
    response,
    generated_data,
):
    generated_data["usage"] = {
        "total_tokens": 0,
    }

    response.text = json.dumps(generated_data)

    with pytest.raises(
        ComparisonGenerationError,
        match="invalid structured comparison",
    ):
        ComparisonGenerationService.parse_response(response)


def test_oversized_response(response):
    response.text = "x" * (ComparisonGenerationService.MAX_RESPONSE_CHARACTERS + 1)

    with pytest.raises(
        ComparisonGenerationError,
        match="response size limit",
    ):
        ComparisonGenerationService.parse_response(response)


@pytest.mark.parametrize(
    "error",
    [AttributeError, TypeError, ValueError],
)
def test_response_text_read_failure(error):
    class BrokenResponse:
        def __init__(self):
            self.candidates = [
                SimpleNamespace(
                    finish_reason=types.FinishReason.STOP,
                )
            ]

        @property
        def text(self):
            raise error("Unreadable response.")

    with pytest.raises(
        ComparisonGenerationError,
        match="Unable to read",
    ):
        ComparisonGenerationService.parse_response(BrokenResponse())


@pytest.mark.parametrize(
    "candidates",
    [None, []],
)
def test_missing_candidates(response, candidates):
    response.candidates = candidates

    with pytest.raises(
        ComparisonGenerationError,
        match="no comparison candidates",
    ):
        ComparisonGenerationService.parse_response(response)


def test_multiple_candidates(response):
    response.candidates *= 2

    with pytest.raises(
        ComparisonGenerationError,
        match="Unexpected number",
    ):
        ComparisonGenerationService.parse_response(response)


@pytest.mark.parametrize(
    "reason",
    [
        types.FinishReason.MAX_TOKENS,
        types.FinishReason.SAFETY,
        types.FinishReason.RECITATION,
        None,
    ],
)
def test_incomplete_generation(response, reason):
    response.candidates[0].finish_reason = reason

    with pytest.raises(
        ComparisonGenerationError,
        match="did not complete",
    ):
        ComparisonGenerationService.parse_response(response)


def test_missing_finish_reason(response):
    del response.candidates[0].finish_reason

    with pytest.raises(
        ComparisonGenerationError,
        match="did not complete",
    ):
        ComparisonGenerationService.parse_response(response)


def test_usage_extraction(response):
    usage = ComparisonGenerationService.extract_usage(response)

    assert usage.input_tokens == 1000
    assert usage.output_tokens == 300
    assert usage.total_tokens == 1300


def test_missing_usage_metadata(response):
    response.usage_metadata = None

    usage = ComparisonGenerationService.extract_usage(response)

    assert usage.input_tokens == 0
    assert usage.output_tokens == 0
    assert usage.total_tokens == 0


def test_absent_usage_metadata():
    usage = ComparisonGenerationService.extract_usage(SimpleNamespace())

    assert usage.total_tokens == 0


def test_partial_usage_metadata(response):
    response.usage_metadata = SimpleNamespace(
        prompt_token_count=100,
    )

    usage = ComparisonGenerationService.extract_usage(response)

    assert usage.input_tokens == 100
    assert usage.output_tokens == 0
    assert usage.total_tokens == 0


@pytest.mark.parametrize(
    "field",
    [
        "prompt_token_count",
        "candidates_token_count",
        "total_token_count",
    ],
)
@pytest.mark.parametrize(
    "value",
    [-1, True, "100", 1.5],
)
def test_invalid_usage_metadata(
    response,
    field,
    value,
):
    setattr(
        response.usage_metadata,
        field,
        value,
    )

    with pytest.raises(
        ComparisonGenerationError,
        match="Invalid Gemini token usage",
    ):
        ComparisonGenerationService.extract_usage(response)


def test_client_closed_after_parse_failure(
    service,
    client,
    response,
    request_data,
    context_data,
):
    response.text = "{invalid"

    with pytest.raises(ComparisonGenerationError):
        service.generate(
            request_data,
            context_data,
        )

    client.close.assert_called_once_with()


def test_client_closed_after_usage_failure(
    service,
    client,
    response,
    request_data,
    context_data,
):
    response.usage_metadata.total_token_count = -1

    with pytest.raises(ComparisonGenerationError):
        service.generate(
            request_data,
            context_data,
        )

    client.close.assert_called_once_with()


def test_no_automatic_generation_retry(
    service,
    client,
    response,
    request_data,
    context_data,
):
    response.text = "{invalid"

    with pytest.raises(ComparisonGenerationError):
        service.generate(
            request_data,
            context_data,
        )

    client.models.generate_content.assert_called_once()


def test_repeated_generation(
    service,
    client,
    client_factory,
    request_data,
    context_data,
):
    first = service.generate(
        request_data,
        context_data,
    )

    second = service.generate(
        request_data,
        context_data,
    )

    assert first.generated == second.generated

    assert client_factory.call_count == 2

    assert client.close.call_count == 2


def test_orders_complete_results_without_changing_citation_ownership(
    service,
    generated_data,
    request_data,
):
    request_data = ComparisonRequest.model_validate(
        {**request_data.model_dump(), "dimensions": ["architecture", "methodology"]}
    )
    architecture = generated_data["comparisons"][0]
    architecture["findings"].reverse()
    methodology = deepcopy(architecture)
    methodology["dimension"] = "methodology"
    generated_data["comparisons"] = [methodology, architecture]
    generated = GeneratedComparison.model_validate(generated_data)

    ordered = service.order_findings(request_data, generated)

    assert [
        dimension.dimension for dimension in ordered.comparisons
    ] == request_data.dimensions
    for item in ordered.comparisons:
        assert [
            (finding.document_id, finding.source_ids) for finding in item.findings
        ] == [
            (PAPER_A, [1]),
            (PAPER_B, [2]),
        ]

    generated.comparisons.pop()
    assert service.order_findings(request_data, generated) is generated
