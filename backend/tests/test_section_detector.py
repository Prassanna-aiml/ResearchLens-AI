import pymupdf
import pytest

from app.ingestion.section_detector import (
    LayoutLine,
    OutlineEntry,
    SectionDetector,
    normalize_heading,
    split_heading,
)


@pytest.fixture
def detector():
    return SectionDetector()


def make_line(
    text,
    font_size=10.0,
    bold=True,
    bbox=(10.0, 20.0, 100.0, 30.0),
):
    return LayoutLine(
        text=text,
        font_size=font_size,
        bold=bold,
        bbox=bbox,
    )


def detect(
    detector,
    text,
    lines,
    page_number=2,
    outline=None,
    document_title="",
):
    return detector.detect_page(
        page_number=page_number,
        text=text,
        lines=lines,
        outline=outline or [],
        body_font_size=10.0,
        document_title=document_title,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (" Introduction ", "introduction"),
        ("RELATED    WORK", "related work"),
        ("Model\tArchitecture", "model architecture"),
        ("ＡＢＳＴＲＡＣＴ", "abstract"),
        ("", ""),
    ],
)
def test_normalize_heading(text, expected):
    assert normalize_heading(text) == expected


@pytest.mark.parametrize(
    ("text", "number", "title"),
    [
        ("1 Introduction", "1", "Introduction"),
        ("1. Introduction", "1", "Introduction"),
        ("3.5 Positional Encoding", "3.5", "Positional Encoding"),
        ("3.2.1 Attention", "3.2.1", "Attention"),
        ("Abstract", None, "Abstract"),
        ("Related   Work", None, "Related Work"),
        ("2024 Research", None, "2024 Research"),
        ("3.5", None, "3.5"),
    ],
)
def test_split_heading(text, number, title):
    assert split_heading(text) == (number, title)


def test_body_font_estimation(detector):
    lines = [
        make_line(
            "Ordinary body text with sufficient length.",
            font_size=10.1,
            bold=False,
        ),
        make_line(
            "Another long body paragraph for estimation.",
            font_size=9.9,
            bold=False,
        ),
        make_line(
            "Large heading that must not affect estimation",
            font_size=18,
            bold=True,
        ),
    ]

    assert detector.estimate_body_font(lines) == 10.0


def test_body_font_weighted_by_text_length(detector):
    lines = [
        make_line("a" * 100, font_size=11, bold=False),
        make_line("b" * 35, font_size=9, bold=False),
        make_line("c" * 35, font_size=9, bold=False),
    ]

    assert detector.estimate_body_font(lines) == 11.0


def test_body_font_fallback(detector):
    assert detector.estimate_body_font([]) == 10.0

    assert detector.estimate_body_font(
        [make_line("Short heading", font_size=18)]
    ) == 10.0


def test_merge_numbered_heading(detector):
    lines = [
        make_line(
            "3.5",
            bbox=(10, 20, 30, 30),
        ),
        make_line(
            "Positional Encoding",
            bbox=(40, 20, 160, 30),
        ),
    ]

    merged = detector.merge_numbered_lines(lines)

    assert len(merged) == 1
    assert merged[0].text == "3.5 Positional Encoding"
    assert merged[0].bbox == (10, 20, 160, 30)
    assert merged[0].bold is True


@pytest.mark.parametrize(
    ("number_bold", "title_bold", "title_size", "bbox"),
    [
        (False, True, 10, (40, 20, 160, 30)),
        (True, False, 10, (40, 20, 160, 30)),
        (True, True, 12, (40, 20, 160, 30)),
        (True, True, 10, (40, 25, 160, 35)),
        (True, True, 10, (100, 20, 200, 30)),
        (True, True, 10, (20, 20, 160, 30)),
    ],
)
def test_reject_invalid_geometric_merge(
    detector,
    number_bold,
    title_bold,
    title_size,
    bbox,
):
    lines = [
        make_line(
            "3.5",
            bold=number_bold,
            bbox=(10, 20, 30, 30),
        ),
        make_line(
            "Positional Encoding",
            font_size=title_size,
            bold=title_bold,
            bbox=bbox,
        ),
    ]

    assert detector.merge_numbered_lines(lines) == lines


def test_numeric_fragments_not_merged(detector):
    lines = [
        make_line("3.5", bbox=(10, 20, 30, 30)),
        make_line("42.7", bbox=(40, 20, 70, 30)),
    ]

    assert detector.merge_numbered_lines(lines) == lines


@pytest.mark.parametrize(
    "title",
    [
        "",
        "123.45",
        "Figure 1 Architecture",
        "Fig. 2 Results",
        "Table 3 Performance",
        "Algorithm 1 Training",
        "Equation 2 Attention",
        "An ordinary sentence.",
        "Encoder:",
        "Why is this important?",
        "x" * 121,
        "word " * 19,
    ],
)
def test_reject_implausible_title(detector, title):
    assert not detector.is_plausible_title(title)


@pytest.mark.parametrize(
    "title",
    [
        "Abstract",
        "Positional Encoding",
        "Multi-Head Attention",
        "Why Self-Attention",
        "Results and Discussion",
    ],
)
def test_accept_plausible_title(detector, title):
    assert detector.is_plausible_title(title)


def test_standalone_heading_alignment(detector):
    text = "Previous paragraph.\nIntroduction\nBody text."

    spans = detector.find_heading_spans(
        text,
        "Introduction",
        None,
    )

    assert len(spans) == 1
    start, end = spans[0]
    assert text[start:end] == "Introduction"


def test_numbered_heading_alignment(detector):
    text = "Previous text.\n3.5   Positional Encoding\nBody."

    spans = detector.find_heading_spans(
        text,
        "Positional Encoding",
        "3.5",
    )

    assert len(spans) == 1
    start, end = spans[0]
    assert text[start:end] == "3.5   Positional Encoding"


def test_case_insensitive_alignment(detector):
    spans = detector.find_heading_spans(
        "INTRODUCTION\nBody text.",
        "Introduction",
        None,
    )

    assert spans == [(0, 12)]


def test_reject_heading_inside_sentence(detector):
    spans = detector.find_heading_spans(
        "This Introduction describes the model.",
        "Introduction",
        None,
    )

    assert spans == []


def test_duplicate_heading_alignment(detector):
    spans = detector.find_heading_spans(
        "Results\nBody.\nResults\nMore body.",
        "Results",
        None,
    )

    assert len(spans) == 2


@pytest.mark.parametrize(
    "separator",
    ["  ", "        ", ": ", ":  "],
)
def test_inline_heading_alignment(detector, separator):
    text = (
        f"Acknowledgements{separator}"
        "We thank the reviewers."
    )

    spans = detector.find_inline_heading_spans(
        text,
        "Acknowledgements",
    )

    assert len(spans) == 1
    start, end = spans[0]

    assert text[start:end] == (
        f"Acknowledgements{separator}"
    )
    assert text[end:] == "We thank the reviewers."


def test_inline_heading_rejects_ordinary_sentence(detector):
    spans = detector.find_inline_heading_spans(
        "Results demonstrate improved performance.",
        "Results",
    )

    assert spans == []


def test_inline_heading_requires_known_title(detector):
    spans = detector.find_inline_heading_spans(
        "Unknown Heading    Some content.",
        "Unknown Heading",
    )

    assert spans == []


def test_outline_detection(detector):
    headings = detect(
        detector,
        text="Attention\nBody text.",
        lines=[make_line("Attention", bold=False)],
        outline=[OutlineEntry("Attention", 2, 2)],
    )

    assert len(headings) == 1
    assert headings[0].title == "Attention"
    assert headings[0].level == 2
    assert headings[0].detection_method == "outline"


def test_outline_matching_is_page_specific(detector):
    headings = detect(
        detector,
        text="Attention\nBody text.",
        lines=[make_line("Attention", bold=False)],
        outline=[OutlineEntry("Attention", 2, 3)],
    )

    assert headings == []


def test_outline_takes_precedence(detector):
    headings = detect(
        detector,
        text="3.5 Positional Encoding\nBody text.",
        lines=[make_line("3.5 Positional Encoding")],
        outline=[OutlineEntry("Positional Encoding", 3, 2)],
    )

    assert len(headings) == 1
    assert headings[0].level == 3
    assert headings[0].detection_method == "outline"


def test_known_heading_detection(detector):
    headings = detect(
        detector,
        text="Introduction\nBody text.",
        lines=[make_line("Introduction")],
    )

    assert len(headings) == 1
    assert headings[0].level == 1
    assert headings[0].detection_method == "known_heading"


def test_known_heading_with_larger_font(detector):
    headings = detect(
        detector,
        text="Introduction\nBody text.",
        lines=[
            make_line(
                "Introduction",
                font_size=12,
                bold=False,
            )
        ],
    )

    assert len(headings) == 1


def test_known_heading_requires_visual_evidence(detector):
    headings = detect(
        detector,
        text="Introduction\nBody text.",
        lines=[make_line("Introduction", bold=False)],
    )

    assert headings == []


def test_numbered_heading_detection(detector):
    headings = detect(
        detector,
        text="3.2.1 Attention\nBody text.",
        lines=[make_line("3.2.1 Attention")],
    )

    assert len(headings) == 1
    assert headings[0].number == "3.2.1"
    assert headings[0].level == 3
    assert headings[0].detection_method == "numbered_heading"


def test_typography_detection(detector):
    headings = detect(
        detector,
        text="Attention Mechanisms\nBody text.",
        lines=[
            make_line("Attention Mechanisms", font_size=12)
        ],
    )

    assert len(headings) == 1
    assert headings[0].detection_method == "typography"


def test_first_page_typography_is_conservative(detector):
    headings = detect(
        detector,
        text="A New Research Paper\nBody text.",
        lines=[
            make_line("A New Research Paper", font_size=20)
        ],
        page_number=1,
    )

    assert headings == []


def test_document_title_excluded(detector):
    headings = detect(
        detector,
        text="A New Research Paper\nBody text.",
        lines=[
            make_line("A New Research Paper", font_size=20)
        ],
        document_title="A New Research Paper",
    )

    assert headings == []


def test_inline_heading_detection(detector):
    text = "Acknowledgements    We thank the reviewers."

    headings = detect(
        detector,
        text=text,
        lines=[make_line("Acknowledgements")],
    )

    assert len(headings) == 1
    assert headings[0].detection_method == "inline_heading"
    assert text[headings[0].end_char:] == (
        "We thank the reviewers."
    )


def test_ambiguous_heading_skipped(detector):
    headings = detect(
        detector,
        text="Results\nBody.\nResults\nMore body.",
        lines=[make_line("Results")],
    )

    assert headings == []


def test_unaligned_heading_skipped(detector):
    headings = detect(
        detector,
        text="Ordinary body text.",
        lines=[make_line("Introduction")],
    )

    assert headings == []


def test_duplicate_layout_lines_deduplicated(detector):
    headings = detect(
        detector,
        text="Results\nBody text.",
        lines=[
            make_line("Results"),
            make_line("Results"),
        ],
    )

    assert len(headings) == 1


def test_headings_sorted_by_text_position(detector):
    text = "Introduction\nBody.\nResults\nMore body."

    headings = detect(
        detector,
        text=text,
        lines=[
            make_line("Results"),
            make_line("Introduction"),
        ],
    )

    assert [heading.title for heading in headings] == [
        "Introduction",
        "Results",
    ]


def test_empty_page(detector):
    assert detect(detector, "", []) == []


def test_extract_lines_from_real_pdf_page(detector):
    with pymupdf.open() as document:
        page = document.new_page()

        page.insert_text(
            (72, 72),
            "Introduction",
            fontsize=14,
            fontname="hebo",
        )

        page.insert_text(
            (72, 100),
            "This is ordinary research body text.",
            fontsize=10,
            fontname="helv",
        )

        lines = detector.extract_lines(page)

    assert len(lines) == 2
    assert lines[0].text == "Introduction"
    assert lines[0].bold is True
    assert lines[0].font_size == pytest.approx(14)

    assert lines[1].bold is False
    assert lines[1].font_size == pytest.approx(10)


def test_extract_pdf_outline(detector):
    with pymupdf.open() as document:
        document.new_page()
        document.new_page()

        document.set_toc(
            [
                [1, "1 Introduction", 1],
                [2, "1.1 Motivation", 2],
            ]
        )

        entries = detector.extract_outline(document)

    assert entries == [
        OutlineEntry("Introduction", 1, 1),
        OutlineEntry("Motivation", 2, 2),
    ]


def test_extract_empty_outline(detector):
    with pymupdf.open() as document:
        document.new_page()

        assert detector.extract_outline(document) == []


def test_extract_blank_page(detector):
    with pymupdf.open() as document:
        page = document.new_page()

        assert detector.extract_lines(page) == []
