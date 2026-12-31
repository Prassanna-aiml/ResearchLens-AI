import pytest

from app.multimodal.visual_reference_parser import (
    parse_visual_references,
)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Explain Figure 1", ["Figure 1"]),
        ("Explain figure 2", ["Figure 2"]),
        ("Explain FIGURE 3", ["Figure 3"]),
        ("Explain Fig. 4", ["Figure 4"]),
        ("Explain Fig 5", ["Figure 5"]),
        ("Explain Table 2", ["Table 2"]),
        (
            "Compare Figures 1 and 2",
            ["Figure 1", "Figure 2"],
        ),
        (
            "Compare Figures 1, 2 and 3",
            ["Figure 1", "Figure 2", "Figure 3"],
        ),
        (
            "Compare Figures 1, 2, and 3",
            ["Figure 1", "Figure 2", "Figure 3"],
        ),
        (
            "Compare Figures 1 & 2",
            ["Figure 1", "Figure 2"],
        ),
        (
            "Compare Tables 1 and 2",
            ["Table 1", "Table 2"],
        ),
        (
            "Explain Figure 1 and Table 2",
            ["Figure 1", "Table 2"],
        ),
        (
            "Figure 1, Figure 1 and Figure 2",
            ["Figure 1", "Figure 2"],
        ),
        (
            "Table 2 and Figure 2",
            ["Table 2", "Figure 2"],
        ),
        (
            "Explain Figure 2a",
            ["Figure 2a"],
        ),
        (
            "Explain Figure 3.2",
            ["Figure 3.2"],
        ),
        (
            "Compare Figures 3.1 and 3.2",
            ["Figure 3.1", "Figure 3.2"],
        ),
        ("Explain attention", []),
        ("Explain section 2", []),
        ("Explain equation 4", []),
        ("Explain page 3", []),
        ("Explain the figures", []),
        ("", []),
        ("Figure", []),
        ("Table", []),
        ("Configure 1", []),
    ],
)
def test_parse_visual_references(query, expected):
    references = parse_visual_references(query)

    assert [
        reference.label
        for reference in references
    ] == expected


def test_reference_order_is_preserved():
    references = parse_visual_references(
        "Compare Figures 3, 1 and 2"
    )

    assert [
        reference.label
        for reference in references
    ] == ["Figure 3", "Figure 1", "Figure 2"]


def test_repeated_references_are_deduplicated():
    references = parse_visual_references(
        "Figure 1 and Fig. 1 and FIGURE 1"
    )

    assert len(references) == 1
