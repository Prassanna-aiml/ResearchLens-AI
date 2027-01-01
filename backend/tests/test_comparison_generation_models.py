from copy import deepcopy

import pytest
from google.genai import types
from pydantic import ValidationError

from app.comparison.generation_models import (
    ComparisonGenerationResult,
    GeneratedComparison,
    build_comparison_response_schema,
    build_dimension_schema,
    build_finding_schema,
    limitations_schema,
    source_ids_schema,
    string_schema,
)
from app.models.comparison import (
    ComparabilityStatus,
    ComparisonDimension,
    FindingStatus,
)
from app.models.rag import TokenUsage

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
def generated(generated_data):
    return GeneratedComparison.model_validate(generated_data)


def test_valid_generated_comparison(generated):
    assert len(generated.comparisons) == 1

    assert generated.comparisons[0].dimension == ComparisonDimension.ARCHITECTURE


def test_summary_normalization(generated_data):
    generated_data["summary"] = "  Research summary.  "

    result = GeneratedComparison.model_validate(generated_data)

    assert result.summary == "Research summary."


@pytest.mark.parametrize(
    "summary",
    ["", " ", "\n\t", "x" * 6001],
)
def test_invalid_summary(generated_data, summary):
    generated_data["summary"] = summary

    with pytest.raises(ValidationError):
        GeneratedComparison.model_validate(generated_data)


def test_limitation_normalization(generated_data):
    generated_data["limitations"] = [
        "  Different datasets.  ",
        "\nDifferent hardware.\n",
    ]

    result = GeneratedComparison.model_validate(generated_data)

    assert result.limitations == [
        "Different datasets.",
        "Different hardware.",
    ]


@pytest.mark.parametrize(
    "limitations",
    [
        [""],
        [" "],
        ["\n\t"],
        ["x" * 2001],
        ["Limitation"] * 21,
    ],
)
def test_invalid_limitations(
    generated_data,
    limitations,
):
    generated_data["limitations"] = limitations

    with pytest.raises(ValidationError):
        GeneratedComparison.model_validate(generated_data)


def test_default_limitations(generated_data):
    del generated_data["limitations"]

    result = GeneratedComparison.model_validate(generated_data)

    assert result.limitations == []


def test_empty_comparisons(generated_data):
    generated_data["comparisons"] = []

    with pytest.raises(ValidationError):
        GeneratedComparison.model_validate(generated_data)


def test_too_many_comparisons(generated_data):
    generated_data["comparisons"] *= 9

    with pytest.raises(ValidationError):
        GeneratedComparison.model_validate(generated_data)


def test_duplicate_dimensions(generated_data):
    generated_data["comparisons"].append(deepcopy(generated_data["comparisons"][0]))

    with pytest.raises(
        ValidationError,
        match="dimensions must be unique",
    ):
        GeneratedComparison.model_validate(generated_data)


def test_unknown_dimension(generated_data):
    generated_data["comparisons"][0]["dimension"] = "unknown"

    with pytest.raises(ValidationError):
        GeneratedComparison.model_validate(generated_data)


@pytest.mark.parametrize(
    "field",
    [
        "model",
        "status",
        "sources",
        "generation_time_ms",
        "usage",
    ],
)
def test_backend_fields_rejected(
    generated_data,
    field,
):
    generated_data[field] = "untrusted"

    with pytest.raises(ValidationError):
        GeneratedComparison.model_validate(generated_data)


@pytest.mark.parametrize(
    "source_ids",
    [[0], [-1], ["1"], [True], [1.5], [1, 1]],
)
def test_invalid_source_ids(
    generated_data,
    source_ids,
):
    generated_data["comparisons"][0]["findings"][0]["source_ids"] = source_ids

    with pytest.raises(ValidationError):
        GeneratedComparison.model_validate(generated_data)


def test_invalid_document_id(generated_data):
    generated_data["comparisons"][0]["findings"][0]["document_id"] = "invalid"

    with pytest.raises(ValidationError):
        GeneratedComparison.model_validate(generated_data)


def test_unsupported_finding_with_citations(
    generated_data,
):
    generated_data["comparisons"][0]["findings"][0]["status"] = "insufficient_evidence"

    with pytest.raises(ValidationError):
        GeneratedComparison.model_validate(generated_data)


def test_supported_finding_without_citations(
    generated_data,
):
    generated_data["comparisons"][0]["findings"][0]["source_ids"] = []

    with pytest.raises(ValidationError):
        GeneratedComparison.model_validate(generated_data)


def test_synthesis_with_unknown_citation(
    generated_data,
):
    generated_data["comparisons"][0]["source_ids"] = [1, 2, 99]

    with pytest.raises(ValidationError):
        GeneratedComparison.model_validate(generated_data)


def test_all_insufficient_evidence(generated_data):
    comparison = generated_data["comparisons"][0]

    for finding in comparison["findings"]:
        finding["status"] = "insufficient_evidence"
        finding["finding"] = "Evidence unavailable."
        finding["source_ids"] = []

    comparison["comparability"] = "insufficient_evidence"

    comparison["source_ids"] = []
    comparison["synthesis"] = "A comparison cannot be established."

    comparison["limitations"] = ["Relevant evidence is unavailable."]

    result = GeneratedComparison.model_validate(generated_data)

    assert (
        result.comparisons[0].comparability == ComparabilityStatus.INSUFFICIENT_EVIDENCE
    )


def test_generation_result(generated):
    result = ComparisonGenerationResult(
        generated=generated,
        model="test-model",
        generation_time_ms=125.5,
        usage=TokenUsage(
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
        ),
    )

    assert result.model == "test-model"
    assert result.generation_time_ms == 125.5
    assert result.usage.total_tokens == 150


def test_default_usage(generated):
    result = ComparisonGenerationResult(
        generated=generated,
        model="test-model",
        generation_time_ms=0,
    )

    assert result.usage.input_tokens == 0
    assert result.usage.output_tokens == 0
    assert result.usage.total_tokens == 0


def test_model_normalization(generated):
    result = ComparisonGenerationResult(
        generated=generated,
        model="  test-model  ",
        generation_time_ms=0,
    )

    assert result.model == "test-model"


@pytest.mark.parametrize(
    "model",
    ["", " ", "\n\t", "x" * 201],
)
def test_invalid_model(generated, model):
    with pytest.raises(ValidationError):
        ComparisonGenerationResult(
            generated=generated,
            model=model,
            generation_time_ms=0,
        )


@pytest.mark.parametrize(
    "duration",
    [-1, float("nan"), float("inf")],
)
def test_invalid_generation_time(
    generated,
    duration,
):
    with pytest.raises(ValidationError):
        ComparisonGenerationResult(
            generated=generated,
            model="test-model",
            generation_time_ms=duration,
        )


@pytest.mark.parametrize(
    "field",
    [
        "input_tokens",
        "output_tokens",
        "total_tokens",
    ],
)
def test_negative_usage(generated, field):
    usage = TokenUsage(**{field: -1})

    with pytest.raises(
        ValidationError,
        match="Token usage cannot be negative",
    ):
        ComparisonGenerationResult(
            generated=generated,
            model="test-model",
            generation_time_ms=0,
            usage=usage,
        )


def test_generated_json_roundtrip(generated):
    restored = GeneratedComparison.model_validate_json(generated.model_dump_json())

    assert restored == generated


def test_generation_result_roundtrip(generated):
    result = ComparisonGenerationResult(
        generated=generated,
        model="test-model",
        generation_time_ms=100,
    )

    restored = ComparisonGenerationResult.model_validate_json(result.model_dump_json())

    assert restored == result


def test_string_schema():
    schema = string_schema()

    assert schema.type == types.Type.STRING
    assert schema.enum is None


def test_string_enum_schema():
    schema = string_schema(["first", "second"])

    assert schema.enum == ["first", "second"]


def test_source_ids_schema():
    schema = source_ids_schema()

    assert schema.type == types.Type.ARRAY
    assert schema.items.type == types.Type.INTEGER
    assert schema.max_items is None


def test_limitations_schema():
    schema = limitations_schema()

    assert schema.type == types.Type.ARRAY
    assert schema.items.type == types.Type.STRING
    assert schema.max_items is None


def test_finding_schema_properties():
    schema = build_finding_schema()

    expected = {
        "document_id",
        "status",
        "finding",
        "source_ids",
    }

    assert schema.type == types.Type.OBJECT
    assert set(schema.properties) == expected
    assert set(schema.required) == expected


def test_finding_status_schema():
    schema = build_finding_schema()

    assert set(schema.properties["status"].enum) == {
        status.value for status in FindingStatus
    }


def test_dimension_schema_properties():
    schema = build_dimension_schema()

    expected = {
        "dimension",
        "findings",
        "comparability",
        "synthesis",
        "source_ids",
        "limitations",
    }

    assert set(schema.properties) == expected
    assert set(schema.required) == expected


def test_dimension_enum_schema():
    schema = build_dimension_schema()

    assert set(schema.properties["dimension"].enum) == {
        dimension.value for dimension in ComparisonDimension
    }


def test_comparability_enum_schema():
    schema = build_dimension_schema()

    assert set(schema.properties["comparability"].enum) == {
        status.value for status in ComparabilityStatus
    }


def test_finding_array_bounds():
    schema = build_dimension_schema()

    findings = schema.properties["findings"]

    assert findings.min_items is None
    assert findings.max_items is None
    assert findings.items.type == types.Type.OBJECT


def test_root_schema():
    schema = build_comparison_response_schema()

    expected = {
        "comparisons",
        "summary",
        "limitations",
    }

    assert schema.type == types.Type.OBJECT
    assert set(schema.properties) == expected
    assert set(schema.required) == expected


def test_comparison_array_bounds():
    schema = build_comparison_response_schema()

    comparisons = schema.properties["comparisons"]

    assert comparisons.min_items is None
    assert comparisons.max_items is None


def test_schema_matches_generation_model():
    schema = build_comparison_response_schema()

    assert set(schema.properties) == set(GeneratedComparison.model_fields)


def test_schema_is_deterministic():
    first = build_comparison_response_schema()
    second = build_comparison_response_schema()

    assert first.model_dump() == second.model_dump()


def test_schema_instances_are_independent():
    first = build_comparison_response_schema()
    second = build_comparison_response_schema()

    first.properties.pop("summary")

    assert "summary" in second.properties


def test_sdk_configuration_compatibility():
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=(build_comparison_response_schema()),
    )

    assert config.response_mime_type == "application/json"

    assert config.response_schema is not None

    serialized = config.model_dump_json(exclude_none=True)

    assert "comparisons" in serialized
    assert "source_ids" in serialized
    assert "comparability" in serialized
