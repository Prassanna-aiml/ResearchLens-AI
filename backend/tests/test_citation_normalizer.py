import pytest

from app.multimodal.citation_normalizer import (
    normalize_citations,
)
from app.multimodal.citation_validator import (
    MultimodalCitationValidator,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("[1, 2]", "[1][2]"),
        ("[2, 4, 6]", "[2][4][6]"),
        ("[1,2,3]", "[1][2][3]"),
        ("[1 , 2]", "[1][2]"),
        ("[1,\t2]", "[1][2]"),
        ("[10, 20]", "[10][20]"),
        ("[2, 2]", "[2][2]"),
        ("[6, 2]", "[6][2]"),
        ("[6]", "[6]"),
        ("[1][2]", "[1][2]"),
        ("[1-3]", "[1-3]"),
        ("[01, 6]", "[01, 6]"),
        ("[0, 6]", "[0, 6]"),
        ("[1, -2]", "[1, -2]"),
        ("[Source 6]", "[Source 6]"),
        ("[1,]", "[1,]"),
        ("[1,,2]", "[1,,2]"),
        ("[1.5, 2]", "[1.5, 2]"),
        ("[1, 2", "[1, 2"),
        ("[]", "[]"),
        ("", ""),
        ("INSUFFICIENT_EVIDENCE", "INSUFFICIENT_EVIDENCE"),
    ],
)
def test_citation_normalization(raw, expected):
    assert normalize_citations(raw) == expected


def test_multiple_groups():
    answer = (
        "Attention [2, 6]. "
        "Feed-forward network [2, 4, 6]."
    )

    assert normalize_citations(answer) == (
        "Attention [2][6]. "
        "Feed-forward network [2][4][6]."
    )


def test_idempotence():
    answer = "Architecture [2, 4, 6]."

    normalized = normalize_citations(answer)

    assert normalize_citations(normalized) == normalized


def test_preserves_markdown():
    answer = (
        "**Encoder:**\n"
        "- Attention [2, 6].\n"
        "- Feed forward [2, 4, 6]."
    )

    assert normalize_citations(answer) == (
        "**Encoder:**\n"
        "- Attention [2][6].\n"
        "- Feed forward [2][4][6]."
    )


def test_actual_gemini_regression():
    answer = (
        "The encoder consists of identical layers "
        "[2, 6]. Each layer contains multi-head "
        "attention [2, 6] and a feed-forward "
        "network [2, 4, 6]."
    )

    normalized = normalize_citations(answer)

    result = MultimodalCitationValidator().validate(
        normalized,
        set(range(1, 9)),
    )

    assert result.status == "answered"
    assert set(result.cited_source_ids) == {2, 4, 6}


def test_unknown_source_still_rejected():
    normalized = normalize_citations(
        "Transformer architecture [2, 99]."
    )

    assert normalized == (
        "Transformer architecture [2][99]."
    )

    result = MultimodalCitationValidator().validate(
        normalized,
        set(range(1, 9)),
    )

    assert result.status == "invalid_citations"
    assert 99 in result.invalid_source_ids


def test_unsupported_range_still_rejected():
    normalized = normalize_citations(
        "Transformer architecture [1-3]."
    )

    result = MultimodalCitationValidator().validate(
        normalized,
        {1, 2, 3},
    )

    assert result.status == "invalid_citations"


def test_abstention_preserved():
    result = MultimodalCitationValidator().validate(
        normalize_citations("INSUFFICIENT_EVIDENCE"),
        {1, 2, 3},
    )

    assert result.status == "insufficient_evidence"


def test_missing_citations_still_rejected():
    result = MultimodalCitationValidator().validate(
        normalize_citations("The Transformer uses attention."),
        {1, 2, 3},
    )

    assert result.status == "invalid_citations"
