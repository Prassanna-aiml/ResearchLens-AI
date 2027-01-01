from copy import deepcopy

import pytest
from pydantic import ValidationError

from app.evaluation.dataset_models import (
    EvaluationDataset,
    ExpectedOutcome,
)

PAPER_A = "a" * 64
PAPER_B = "b" * 64


@pytest.fixture
def dataset():
    return {
        "schema_version": 1,
        "dataset_name": "ResearchLens Test Dataset",
        "dataset_version": "1.0.0",
        "description": "Synthetic schema validation dataset.",
        "papers": [
            {
                "document_id": PAPER_A,
                "arxiv_id": "1706.03762v7",
                "title": "Attention Is All You Need",
                "filename": "transformer.pdf",
                "page_count": 15,
            },
            {
                "document_id": PAPER_B,
                "arxiv_id": "2501.06425v7",
                "title": "Tensor Product Attention Is All You Need",
                "filename": "tpa.pdf",
                "page_count": 46,
            },
        ],
        "cases": [
            {
                "case_id": "TEXT-001",
                "task": "text",
                "difficulty": "easy",
                "question": "What is multi-head attention?",
                "document_ids": [PAPER_A],
                "expected_outcome": "answer",
                "reference_answer": "Attention uses multiple heads.",
                "evidence": [
                    {
                        "evidence_id": "E001",
                        "document_id": PAPER_A,
                        "page_number": 4,
                        "modality": "text",
                        "reference_text": "Synthetic attention evidence.",
                    }
                ],
                "expected_claims": [
                    {
                        "claim_id": "C001",
                        "statement": "Multiple attention heads are used.",
                        "evidence_ids": ["E001"],
                    }
                ],
            }
        ],
    }


def test_valid_dataset(dataset):
    result = EvaluationDataset.model_validate(dataset)

    assert result.schema_version == 1
    assert len(result.papers) == 2
    assert len(result.cases) == 1


def test_json_roundtrip(dataset):
    result = EvaluationDataset.model_validate(dataset)

    restored = EvaluationDataset.model_validate_json(result.model_dump_json())

    assert restored == result


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", 2),
        ("dataset_name", ""),
        ("dataset_name", "   "),
        ("dataset_version", ""),
        ("description", ""),
        ("papers", []),
        ("cases", []),
        ("unexpected_field", True),
    ],
)
def test_invalid_dataset_fields(dataset, field, value):
    dataset[field] = value

    with pytest.raises(ValidationError):
        EvaluationDataset.model_validate(dataset)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("document_id", "invalid"),
        ("document_id", "A" * 64),
        ("page_count", 0),
        ("page_count", -1),
        ("page_count", True),
        ("page_count", "15"),
        ("title", ""),
        ("filename", ""),
        ("arxiv_id", ""),
    ],
)
def test_invalid_paper_fields(dataset, field, value):
    dataset["papers"][0][field] = value

    with pytest.raises(ValidationError):
        EvaluationDataset.model_validate(dataset)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("case_id", ""),
        ("question", " "),
        ("task", "unknown"),
        ("difficulty", "expert"),
        ("expected_outcome", "unknown"),
        ("document_ids", []),
        ("document_ids", [PAPER_A, PAPER_A]),
        ("document_ids", ["c" * 64]),
        ("reference_answer", None),
        ("reference_answer", ""),
        ("evidence", []),
        ("expected_claims", []),
        ("expected_tool", "text_rag"),
        ("comparison_dimensions", ["architecture"]),
        ("task", "abstention"),
        ("task", "comparison"),
        ("task", "multimodal"),
    ],
)
def test_invalid_case_fields(dataset, field, value):
    dataset["cases"][0][field] = value

    with pytest.raises(ValidationError):
        EvaluationDataset.model_validate(dataset)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("evidence_id", ""),
        ("document_id", PAPER_B),
        ("page_number", 0),
        ("page_number", 16),
        ("page_number", True),
        ("page_number", "4"),
        ("reference_text", ""),
        ("relevance_grade", 0),
        ("relevance_grade", 4),
        ("relevance_grade", True),
        ("modality", "unknown"),
        ("modality", "figure"),
        ("modality", "table"),
        ("visual_label", "Figure 1"),
    ],
)
def test_invalid_evidence_fields(dataset, field, value):
    dataset["cases"][0]["evidence"][0][field] = value

    with pytest.raises(ValidationError):
        EvaluationDataset.model_validate(dataset)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("claim_id", ""),
        ("statement", ""),
        ("evidence_ids", []),
        ("evidence_ids", ["UNKNOWN"]),
        ("evidence_ids", ["E001", "E001"]),
    ],
)
def test_invalid_claim_fields(dataset, field, value):
    dataset["cases"][0]["expected_claims"][0][field] = value

    with pytest.raises(ValidationError):
        EvaluationDataset.model_validate(dataset)


def test_duplicate_papers(dataset):
    dataset["papers"].append(deepcopy(dataset["papers"][0]))

    with pytest.raises(ValidationError):
        EvaluationDataset.model_validate(dataset)


def test_duplicate_cases(dataset):
    dataset["cases"].append(deepcopy(dataset["cases"][0]))

    with pytest.raises(ValidationError):
        EvaluationDataset.model_validate(dataset)


def test_duplicate_evidence(dataset):
    evidence = dataset["cases"][0]["evidence"]
    evidence.append(deepcopy(evidence[0]))

    with pytest.raises(ValidationError):
        EvaluationDataset.model_validate(dataset)


def test_duplicate_claims(dataset):
    claims = dataset["cases"][0]["expected_claims"]
    claims.append(deepcopy(claims[0]))

    with pytest.raises(ValidationError):
        EvaluationDataset.model_validate(dataset)


def test_valid_abstention_case(dataset):
    case = dataset["cases"][0]

    case.update(
        task="abstention",
        expected_outcome="abstain",
        reference_answer=None,
        evidence=[],
        expected_claims=[],
    )

    result = EvaluationDataset.model_validate(dataset)

    assert result.cases[0].expected_outcome == ExpectedOutcome.ABSTAIN


@pytest.mark.parametrize(
    "field",
    ["reference_answer", "evidence", "expected_claims"],
)
def test_abstention_rejects_positive_ground_truth(dataset, field):
    case = dataset["cases"][0]
    original = deepcopy(case[field])

    case.update(
        task="abstention",
        expected_outcome="abstain",
        reference_answer=None,
        evidence=[],
        expected_claims=[],
    )

    case[field] = original

    with pytest.raises(ValidationError):
        EvaluationDataset.model_validate(dataset)


@pytest.mark.parametrize("modality", ["figure", "table"])
def test_valid_multimodal_case(dataset, modality):
    case = dataset["cases"][0]

    case["task"] = "multimodal"
    case["evidence"][0]["modality"] = modality
    case["evidence"][0]["visual_label"] = f"{modality.title()} 1"

    result = EvaluationDataset.model_validate(dataset)

    assert result.cases[0].evidence[0].modality == modality


@pytest.mark.parametrize(
    "tool",
    ["text_rag", "multimodal_rag"],
)
def test_valid_agentic_case(dataset, tool):
    case = dataset["cases"][0]

    case["task"] = "agentic"
    case["expected_tool"] = tool

    result = EvaluationDataset.model_validate(dataset)

    assert result.cases[0].expected_tool == tool


def test_valid_comparison_case(dataset):
    case = dataset["cases"][0]

    case["task"] = "comparison"
    case["document_ids"] = [PAPER_A, PAPER_B]
    case["comparison_dimensions"] = ["architecture", "methodology"]

    result = EvaluationDataset.model_validate(dataset)

    assert len(result.cases[0].document_ids) == 2
    assert len(result.cases[0].comparison_dimensions) == 2


@pytest.mark.parametrize(
    "dimensions",
    [
        [],
        ["architecture", "architecture"],
        ["unknown"],
    ],
)
def test_invalid_comparison_dimensions(dataset, dimensions):
    case = dataset["cases"][0]

    case["task"] = "comparison"
    case["document_ids"] = [PAPER_A, PAPER_B]
    case["comparison_dimensions"] = dimensions

    with pytest.raises(ValidationError):
        EvaluationDataset.model_validate(dataset)


def test_schema_generation():
    schema = EvaluationDataset.model_json_schema()

    assert schema["title"] == "EvaluationDataset"
    assert "$defs" in schema


def test_unknown_paper_without_evidence(dataset):
    case = dataset["cases"][0]

    case.update(
        task="abstention",
        document_ids=["c" * 64],
        expected_outcome="abstain",
        reference_answer=None,
        evidence=[],
        expected_claims=[],
    )

    with pytest.raises(
        ValidationError,
        match="Case references an unknown paper",
    ):
        EvaluationDataset.model_validate(dataset)
