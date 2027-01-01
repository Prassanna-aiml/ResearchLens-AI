from pathlib import Path

import pytest

from app.evaluation.answer_evaluator import AnswerEvaluator
from app.evaluation.answer_metrics import AnswerMetrics
from app.evaluation.claim_evaluator import ClaimEvaluator
from app.evaluation.dataset_loader import EvaluationDatasetLoader
from app.evaluation.dataset_models import ExpectedClaim

DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "evaluation"
    / "datasets"
    / "research_benchmark_v1.json"
)


@pytest.fixture(scope="module")
def dataset():
    return EvaluationDatasetLoader().load(DATASET_PATH)


@pytest.fixture
def case(dataset):
    return next(c for c in dataset.cases if c.task.value == "text")


@pytest.fixture
def claim():
    return ExpectedClaim(
        claim_id="claim-1",
        statement="The model uses attention",
        evidence_ids=["evidence-1"],
        required=True,
    )


def test_exact_match():
    result = AnswerMetrics.evaluate(
        "The Transformer uses attention.",
        "The Transformer uses attention.",
    )

    assert result.exact_match == 1.0
    assert result.token_precision == 1.0
    assert result.token_recall == 1.0
    assert result.token_f1 == 1.0


def test_case_normalization():
    assert (
        AnswerMetrics.exact_match(
            "TRANSFORMER",
            "transformer",
        )
        == 1.0
    )


def test_whitespace_normalization():
    assert (
        AnswerMetrics.exact_match(
            "attention\n  mechanism",
            "attention mechanism",
        )
        == 1.0
    )


def test_unicode_normalization():
    assert AnswerMetrics.normalize("ＡＢＣ") == "abc"


def test_soft_hyphen():
    assert AnswerMetrics.normalize("trans\u00adformer") == "transformer"


def test_partial_overlap():
    result = AnswerMetrics.evaluate(
        "attention model",
        "attention model architecture",
    )

    assert result.exact_match == 0.0
    assert result.token_precision == 1.0
    assert result.token_recall == pytest.approx(2 / 3)
    assert result.token_f1 == pytest.approx(0.8)


def test_repeated_tokens():
    result = AnswerMetrics.evaluate(
        "attention attention attention",
        "attention",
    )

    assert result.token_precision == pytest.approx(1 / 3)
    assert result.token_recall == 1.0
    assert result.token_f1 == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("answer", "reference"),
    [
        ("", "attention"),
        ("attention", ""),
        ("", ""),
        ("unrelated", "attention"),
    ],
)
def test_zero_overlap(answer, reference):
    result = AnswerMetrics.evaluate(answer, reference)

    assert result.token_f1 == 0.0


def test_numeric_tokenization():
    assert AnswerMetrics.tokenize("28.4 BLEU") == ["28.4", "bleu"]


def test_different_numeric_values():
    result = AnswerMetrics.evaluate(
        "28.4 BLEU",
        "41.8 BLEU",
    )

    assert result.token_f1 == 0.5


def test_claim_exact_match(claim):
    result = ClaimEvaluator.evaluate(
        "The model uses attention.",
        [claim],
    )

    assert result.claim_coverage == 1.0
    assert result.required_claim_coverage == 1.0
    assert result.matched_claims == 1


def test_claim_not_matched(claim):
    result = ClaimEvaluator.evaluate(
        "Unrelated answer.",
        [claim],
    )

    assert result.claim_coverage == 0.0
    assert result.required_claim_coverage == 0.0


def test_claim_inside_longer_answer(claim):
    result = ClaimEvaluator.evaluate(
        "In this paper, the model uses attention. This is its main architecture.",
        [claim],
    )

    assert result.matched_claims == 1


def test_empty_claim_statement():
    assert not ClaimEvaluator.contains_statement(
        "attention",
        "",
    )


def test_no_partial_word_match():
    assert not ClaimEvaluator.contains_statement(
        "transformers",
        "transformer",
    )


def test_no_claims():
    result = ClaimEvaluator.evaluate(
        "Some answer",
        [],
    )

    assert result.total_claims == 0
    assert result.claim_coverage == 0.0
    assert result.required_claim_coverage == 0.0


def test_optional_claim(claim):
    optional = claim.model_copy(update={"required": False})

    result = ClaimEvaluator.evaluate(
        "The model uses attention",
        [optional],
    )

    assert result.claim_coverage == 1.0
    assert result.required_claims == 0
    assert result.required_claim_coverage == 0.0


def test_forbidden_claim_detected(claim):
    result = ClaimEvaluator.evaluate(
        "The model uses attention and recurrence.",
        [claim],
        ["uses attention and recurrence"],
    )

    assert result.forbidden_claim_matches == ("uses attention and recurrence",)


def test_forbidden_claim_not_detected(claim):
    result = ClaimEvaluator.evaluate(
        "The model uses attention.",
        [claim],
        ["uses recurrence"],
    )

    assert result.forbidden_claim_matches == ()


def test_correct_answer_outcome(case):
    result = AnswerEvaluator.evaluate(
        case,
        case.reference_answer,
        "answered",
    )

    assert result.outcome_correct
    assert result.answer_metrics.exact_match == 1.0
    assert result.requires_manual_review


def test_empty_answer_outcome(case):
    result = AnswerEvaluator.evaluate(
        case,
        "",
        "answered",
    )

    assert not result.outcome_correct


@pytest.mark.parametrize(
    "status",
    [
        "partial",
        "insufficient_evidence",
        "invalid_citations",
        "failed",
    ],
)
def test_unsuccessful_answer_outcomes(case, status):
    result = AnswerEvaluator.evaluate(
        case,
        "Some answer",
        status,
    )

    assert not result.outcome_correct


def test_correct_abstention(dataset):
    case = next(c for c in dataset.cases if c.expected_outcome.value == "abstain")

    result = AnswerEvaluator.evaluate(
        case,
        "Insufficient evidence.",
        "insufficient_evidence",
    )

    assert result.outcome_correct
    assert result.answer_metrics is None
    assert result.claim_metrics is None


def test_incorrect_abstention(dataset):
    case = next(c for c in dataset.cases if c.expected_outcome.value == "abstain")

    result = AnswerEvaluator.evaluate(
        case,
        "Unsupported answer",
        "answered",
    )

    assert not result.outcome_correct


def test_invalid_status(case):
    with pytest.raises(ValueError, match="Unsupported"):
        AnswerEvaluator.evaluate(
            case,
            "Answer",
            "unknown",
        )


def test_missing_reference(case):
    modified = case.model_copy(update={"reference_answer": None})

    with pytest.raises(ValueError, match="Reference answer"):
        AnswerEvaluator.evaluate(
            modified,
            "Answer",
            "answered",
        )


def test_paraphrase_requires_manual_review(case):
    result = AnswerEvaluator.evaluate(
        case,
        "A differently worded explanation.",
        "answered",
    )

    assert result.requires_manual_review
