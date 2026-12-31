import pytest

from app.multimodal.citation_validator import (
    MultimodalCitationValidator,
)


@pytest.fixture
def validator():
    return MultimodalCitationValidator()


@pytest.mark.parametrize(
    ("answer", "expected_ids"),
    [
        ("Text evidence [1].", (1,)),
        ("Visual evidence [4].", (4,)),
        ("Combined evidence [1] [4].", (1, 4)),
        ("Repeated citation [1] [1].", (1,)),
        ("Multiple citations [6] [2] [4].", (2, 4, 6)),
        ("Adjacent citations [1][2].", (1, 2)),
        ("Unicode scientific text α [3].", (3,)),
        ("  Evidence [5].  ", (5,)),
    ],
)
def test_valid_citations(
    validator,
    answer,
    expected_ids,
):
    result = validator.validate(
        answer,
        {1, 2, 3, 4, 5, 6},
    )

    assert result.status == "answered"
    assert result.is_valid
    assert result.cited_source_ids == expected_ids
    assert result.invalid_source_ids == ()


@pytest.mark.parametrize(
    ("answer", "invalid_ids"),
    [
        ("Unknown source [99].", (99,)),
        ("Mixed citations [1] [99].", (99,)),
        ("Multiple unknowns [8] [9].", (8, 9)),
        ("Invalid zero source [0].", (0,)),
        ("Repeated unknown [99] [99].", (99,)),
    ],
)
def test_unavailable_citations(
    validator,
    answer,
    invalid_ids,
):
    result = validator.validate(
        answer,
        {1, 2, 3, 4, 5, 6},
    )

    assert result.status == "invalid_citations"
    assert not result.is_valid
    assert result.invalid_source_ids == invalid_ids


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "   ",
        "No citations are supplied.",
        "Source one supports this.",
        "Citation [abc].",
        "Citation [1, 2].",
        "Citation [1-3].",
        "Citation [-1].",
        "Citation [+1].",
        "Citation [01].",
        "Citation [ 1 ].",
        "Citation [1.5].",
        "Citation [999999999999999999999999999999].",
        "Valid [1] but malformed [2, 3].",
        "INSUFFICIENT_EVIDENCE [1]",
        "Answer [1]. INSUFFICIENT_EVIDENCE",
    ],
)
def test_invalid_answers(
    validator,
    answer,
):
    result = validator.validate(
        answer,
        {1, 2, 3},
    )

    assert result.status == "invalid_citations"
    assert not result.is_valid


@pytest.mark.parametrize(
    "answer",
    [
        "INSUFFICIENT_EVIDENCE",
        "  INSUFFICIENT_EVIDENCE  ",
        "\nINSUFFICIENT_EVIDENCE\n",
    ],
)
def test_abstention(
    validator,
    answer,
):
    result = validator.validate(
        answer,
        {1, 2, 3},
    )

    assert result.status == "insufficient_evidence"
    assert result.cited_source_ids == ()
    assert not result.is_valid


@pytest.mark.parametrize(
    "source_ids",
    [
        {0},
        {-1},
        {True},
        {1.5},
        {"1"},
    ],
)
def test_invalid_available_source_ids(
    validator,
    source_ids,
):
    with pytest.raises(ValueError):
        validator.validate(
            "Evidence [1].",
            source_ids,
        )


def test_empty_available_sources(validator):
    result = validator.validate(
        "Evidence [1].",
        set(),
    )

    assert result.status == "invalid_citations"
    assert result.invalid_source_ids == (1,)


def test_empty_evidence_abstention(validator):
    result = validator.validate(
        "INSUFFICIENT_EVIDENCE",
        set(),
    )

    assert result.status == "insufficient_evidence"


def test_noncontiguous_available_sources(validator):
    result = validator.validate(
        "Evidence [2] and [7].",
        {2, 7},
    )

    assert result.status == "answered"
    assert result.cited_source_ids == (2, 7)


def test_text_and_visual_citations_share_namespace(
    validator,
):
    result = validator.validate(
        "The text explains the architecture [1], "
        "which is illustrated in Figure 1 [4].",
        {1, 2, 3, 4, 5, 6},
    )

    assert result.status == "answered"
    assert result.cited_source_ids == (1, 4)
