import pymupdf
import pytest

from app.ingestion.pdf_parser import PDFParser, PDFParserError
from app.ingestion.section_classifier import SectionType
from app.models.document import ParsedDocument


@pytest.fixture
def parser():
    return PDFParser()


def add_line(page, text, y, bold=False, size=10):
    page.insert_text(
        (72, y),
        text,
        fontsize=size,
        fontname="hebo" if bold else "helv",
    )


@pytest.fixture
def research_pdf():
    with pymupdf.open() as document:
        document.set_metadata(
            {
                "title": "Synthetic Research Paper",
                "author": "ResearchLens AI",
                "subject": "Section-aware ingestion testing",
                "keywords": "research, testing, RAG",
            }
        )

        page1 = document.new_page()

        add_line(
            page1,
            "Synthetic Research Paper",
            60,
            bold=True,
            size=18,
        )

        add_line(page1, "ResearchLens AI", 85)

        add_line(
            page1, "Abstract", 120,
            bold=True, size=14,
        )

        add_line(
            page1,
            "This research investigates scientific document retrieval.",
            145,
        )

        add_line(
            page1, "1 Introduction", 190,
            bold=True, size=14,
        )

        add_line(
            page1,
            "Research documents contain hierarchical scientific sections.",
            215,
        )

        page2 = document.new_page()

        add_line(
            page2,
            "This paragraph continues the introductory discussion.",
            60,
        )

        add_line(
            page2, "2 Methodology", 110,
            bold=True, size=14,
        )

        add_line(
            page2,
            "The proposed system extracts document structure.",
            135,
        )

        add_line(
            page2, "2.1 Retrieval Architecture", 180,
            bold=True, size=10,
        )

        add_line(
            page2,
            "Dense and sparse retrieval identify relevant evidence.",
            205,
        )

        page3 = document.new_page()

        add_line(
            page3,
            "The retrieval architecture continues on this page.",
            60,
        )

        add_line(
            page3, "3 Results", 110,
            bold=True, size=14,
        )

        add_line(
            page3,
            "The system successfully preserves scientific structure.",
            135,
        )

        add_line(
            page3, "4 Conclusion", 180,
            bold=True, size=14,
        )

        add_line(
            page3,
            "Section metadata supports structured research retrieval.",
            205,
        )

        document.set_toc(
            [
                [1, "Abstract", 1],
                [1, "1 Introduction", 1],
                [1, "2 Methodology", 2],
                [2, "2.1 Retrieval Architecture", 2],
                [1, "3 Results", 3],
                [1, "4 Conclusion", 3],
            ]
        )

        return document.tobytes()


@pytest.fixture
def parsed(parser, research_pdf):
    return parser.parse(
        file_bytes=research_pdf,
        document_id="synthetic-research",
        filename="research.pdf",
    )


def test_returns_parsed_document(parsed):
    assert isinstance(parsed, ParsedDocument)


def test_document_identity(parsed):
    assert parsed.document_id == "synthetic-research"
    assert parsed.filename == "research.pdf"


def test_page_count(parsed):
    assert parsed.page_count == 3
    assert len(parsed.pages) == 3


def test_document_metadata_preserved(parsed):
    assert parsed.metadata.title == "Synthetic Research Paper"
    assert parsed.metadata.author == "ResearchLens AI"
    assert (
        parsed.metadata.subject
        == "Section-aware ingestion testing"
    )
    assert parsed.metadata.keywords == "research, testing, RAG"


def test_page_numbers_are_sequential(parsed):
    assert [
        page.page_number for page in parsed.pages
    ] == [1, 2, 3]


def test_original_pdf_text_preserved(parsed, research_pdf):
    with pymupdf.open(
        stream=research_pdf,
        filetype="pdf",
    ) as original:
        for page, original_page in zip(
            parsed.pages, original, strict=True
        ):
            expected = original_page.get_text(
                "text", sort=True
            ).strip()

            assert page.text == expected


def test_page_character_counts(parsed):
    for page in parsed.pages:
        assert page.character_count == len(page.text)


def test_page_word_counts(parsed):
    for page in parsed.pages:
        assert page.word_count == len(page.text.split())


def test_document_character_count(parsed):
    assert parsed.total_characters == sum(
        len(page.text) for page in parsed.pages
    )


def test_document_word_count(parsed):
    assert parsed.total_words == sum(
        len(page.text.split()) for page in parsed.pages
    )


def test_image_counts_preserved(parsed, research_pdf):
    with pymupdf.open(
        stream=research_pdf,
        filetype="pdf",
    ) as original:
        expected = [
            len(page.get_images(full=True))
            for page in original
        ]

    assert [
        page.image_count for page in parsed.pages
    ] == expected

    assert parsed.total_images == sum(expected)


def test_every_page_has_section_segments(parsed):
    for page in parsed.pages:
        assert page.sections


def test_section_offsets_are_contiguous(parsed):
    for page in parsed.pages:
        cursor = 0

        for segment in page.sections:
            assert segment.start_char == cursor
            assert segment.end_char > segment.start_char
            assert segment.end_char <= len(page.text)

            cursor = segment.end_char

        assert cursor == len(page.text)


def test_section_segments_reconstruct_original_text(parsed):
    for page in parsed.pages:
        reconstructed = "".join(
            page.text[
                segment.start_char:segment.end_char
            ]
            for segment in page.sections
        )

        assert reconstructed == page.text


def test_all_expected_headings_detected(parsed):
    actual = {
        segment.section.title
        for page in parsed.pages
        for segment in page.sections
        if segment.section is not None
    }

    assert actual == {
        "Abstract",
        "Introduction",
        "Methodology",
        "Retrieval Architecture",
        "Results",
        "Conclusion",
    }


def test_document_title_not_detected_as_section(parsed):
    assert all(
        segment.section is None
        or segment.section.title != parsed.metadata.title
        for page in parsed.pages
        for segment in page.sections
    )


def test_front_matter_remains_unassigned(parsed):
    first_page = parsed.pages[0]
    first_segment = first_page.sections[0]

    assert first_segment.section is None

    text = first_page.text[
        first_segment.start_char:first_segment.end_char
    ]

    assert "Synthetic Research Paper" in text
    assert "ResearchLens AI" in text


def test_abstract_classification(parsed):
    section = parsed.pages[0].sections[1].section

    assert section.title == "Abstract"
    assert section.section_type == SectionType.ABSTRACT


def test_introduction_continues_on_second_page(parsed):
    first_page = parsed.pages[0]
    second_page = parsed.pages[1]

    introduction = first_page.sections[-1].section
    continuation = second_page.sections[0].section

    assert introduction.title == "Introduction"
    assert continuation == introduction
    assert continuation.start_page == 1


def test_methodology_classification(parsed):
    section = next(
        segment.section
        for segment in parsed.pages[1].sections
        if segment.section is not None
        and segment.section.title == "Methodology"
    )

    assert section.section_type == SectionType.METHODOLOGY
    assert section.number == "2"
    assert section.level == 1
    assert section.start_page == 2


def test_subsection_hierarchy(parsed):
    section = parsed.pages[1].sections[-1].section

    assert section.title == "Retrieval Architecture"
    assert section.number == "2.1"
    assert section.level == 2

    assert section.path == [
        "Methodology",
        "Retrieval Architecture",
    ]

    assert section.section_type == SectionType.METHODOLOGY


def test_subsection_continues_on_third_page(parsed):
    previous = parsed.pages[1].sections[-1].section
    continuation = parsed.pages[2].sections[0].section

    assert continuation == previous
    assert continuation.start_page == 2


def test_new_root_resets_previous_hierarchy(parsed):
    results = next(
        segment.section
        for segment in parsed.pages[2].sections
        if segment.section is not None
        and segment.section.title == "Results"
    )

    assert results.path == ["Results"]
    assert results.level == 1
    assert results.section_type == SectionType.RESULTS


def test_conclusion_classification(parsed):
    conclusion = parsed.pages[2].sections[-1].section

    assert conclusion.title == "Conclusion"
    assert conclusion.path == ["Conclusion"]
    assert conclusion.section_type == SectionType.CONCLUSION
    assert conclusion.start_page == 3


def test_outline_detection_provenance(parsed):
    for page in parsed.pages:
        for segment in page.sections:
            if segment.section is not None:
                assert (
                    segment.section.detection_method
                    == "outline"
                )


def test_section_start_page_is_valid(parsed):
    for page in parsed.pages:
        for segment in page.sections:
            if segment.section is not None:
                assert (
                    1
                    <= segment.section.start_page
                    <= page.page_number
                )


def test_section_metadata_json_roundtrip(parsed):
    serialized = parsed.model_dump_json()

    restored = ParsedDocument.model_validate_json(
        serialized
    )

    assert restored == parsed


def test_parser_is_deterministic(parser, research_pdf):
    first = parser.parse(
        research_pdf, "same-id", "research.pdf"
    )

    second = parser.parse(
        research_pdf, "same-id", "research.pdf"
    )

    assert first == second


def test_parser_without_outline(parser):
    with pymupdf.open() as document:
        page = document.new_page()

        add_line(
            page, "Introduction", 72,
            bold=True, size=14,
        )

        add_line(
            page,
            "This paragraph describes the research motivation.",
            100,
        )

        add_line(
            page, "2 Methods", 150,
            bold=True, size=14,
        )

        add_line(
            page,
            "The experimental methodology is described here.",
            180,
        )

        pdf_bytes = document.tobytes()

    result = parser.parse(
        pdf_bytes, "no-outline", "no-outline.pdf"
    )

    sections = [
        segment.section
        for segment in result.pages[0].sections
        if segment.section is not None
    ]

    assert [section.title for section in sections] == [
        "Introduction",
        "Methods",
    ]

    assert all(
        section.detection_method == "known_heading"
        for section in sections
    )


def test_heading_free_document(parser):
    with pymupdf.open() as document:
        page = document.new_page()

        add_line(
            page,
            "This document contains ordinary unstructured text.",
            72,
        )

        pdf_bytes = document.tobytes()

    result = parser.parse(
        pdf_bytes, "unstructured", "unstructured.pdf"
    )

    assert len(result.pages[0].sections) == 1
    assert result.pages[0].sections[0].section is None


def test_blank_pdf_page(parser):
    with pymupdf.open() as document:
        document.new_page()
        pdf_bytes = document.tobytes()

    result = parser.parse(
        pdf_bytes, "blank", "blank.pdf"
    )

    assert result.page_count == 1
    assert result.pages[0].text == ""
    assert result.pages[0].sections == []
    assert result.total_characters == 0
    assert result.total_words == 0


def test_blank_page_preserves_section_state(parser):
    with pymupdf.open() as document:
        first = document.new_page()

        add_line(
            first, "Methods", 72,
            bold=True, size=14,
        )

        add_line(
            first,
            "The methodology starts on the first page.",
            100,
        )

        document.new_page()

        third = document.new_page()

        add_line(
            third,
            "The methodology continues on the third page.",
            72,
        )

        pdf_bytes = document.tobytes()

    result = parser.parse(
        pdf_bytes, "blank-middle", "research.pdf"
    )

    assert result.pages[1].sections == []

    assert (
        result.pages[2].sections[0].section
        == result.pages[0].sections[-1].section
    )


def test_no_state_leakage_between_documents(
    parser, research_pdf
):
    first = parser.parse(
        research_pdf, "first", "first.pdf"
    )

    assert (
        first.pages[-1].sections[-1].section.title
        == "Conclusion"
    )

    with pymupdf.open() as document:
        page = document.new_page()

        add_line(
            page,
            "A completely independent research document.",
            72,
        )

        pdf_bytes = document.tobytes()

    second = parser.parse(
        pdf_bytes, "second", "second.pdf"
    )

    assert second.pages[0].sections[0].section is None


@pytest.mark.parametrize(
    "invalid_bytes",
    [
        b"",
        b"Not a PDF",
        b"%PDF-invalid",
    ],
)
def test_invalid_pdf_rejected(parser, invalid_bytes):
    with pytest.raises(PDFParserError):
        parser.parse(
            invalid_bytes, "invalid", "invalid.pdf"
        )
