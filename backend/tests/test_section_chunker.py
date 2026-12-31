import re

import pytest

from app.ingestion.chunker import DocumentChunker
from app.models.document import (
    DocumentMetadata,
    PageContent,
    ParsedDocument,
)
from app.models.section import PageSection, SectionMetadata


class MockTokenizer:

    def __call__(self, text, **kwargs):

        matches = list(re.finditer(r"\S+", text))

        return {
            "input_ids": list(range(len(matches))),
            "offset_mapping": [
                (match.start(), match.end())
                for match in matches
            ],
        }


def make_section(
    title="Introduction",
    section_type="introduction",
    number="1",
    start_page=1,
):

    return SectionMetadata(
        title=title,
        number=number,
        level=1,
        section_type=section_type,
        path=[title],
        start_page=start_page,
        detection_method="outline",
    )


def make_page(
    text,
    sections=None,
    page_number=1,
):

    return PageContent(
        page_number=page_number,
        text=text,
        character_count=len(text),
        word_count=len(text.split()),
        image_count=0,
        sections=sections or [],
    )


def make_document(*pages):

    return ParsedDocument(
        document_id="test-document",
        filename="research.pdf",
        metadata=DocumentMetadata(),
        page_count=len(pages),
        total_characters=sum(
            page.character_count for page in pages
        ),
        total_words=sum(
            page.word_count for page in pages
        ),
        total_images=0,
        pages=list(pages),
    )


def make_two_section_page():

    introduction = " ".join(
        f"intro{i}" for i in range(12)
    )

    methods = " ".join(
        f"method{i}" for i in range(15)
    )

    text = introduction + "\n" + methods

    boundary = len(introduction) + 1

    return make_page(
        text,
        [
            PageSection(
                start_char=0,
                end_char=boundary,
                section=make_section(),
            ),
            PageSection(
                start_char=boundary,
                end_char=len(text),
                section=make_section(
                    title="Methods",
                    section_type="methodology",
                    number="2",
                ),
            ),
        ],
    )


@pytest.fixture
def chunker():

    return DocumentChunker(
        chunk_size=5,
        chunk_overlap=2,
        tokenizer=MockTokenizer(),
    )


def test_no_chunk_crosses_section_boundary(chunker):

    result = chunker.chunk_document(
        make_document(make_two_section_page())
    )

    for chunk in result.chunks:

        if chunk.section.title == "Introduction":
            assert chunk.end_token <= 12
        else:
            assert chunk.start_token >= 12


def test_complete_token_coverage(chunker):

    result = chunker.chunk_document(
        make_document(make_two_section_page())
    )

    covered = {
        token
        for chunk in result.chunks
        for token in range(
            chunk.start_token,
            chunk.end_token,
        )
    }

    assert covered == set(range(27))


def test_maximum_chunk_size(chunker):

    result = chunker.chunk_document(
        make_document(make_two_section_page())
    )

    assert all(
        0 < chunk.token_count <= 5
        for chunk in result.chunks
    )


def test_overlap_within_sections(chunker):

    result = chunker.chunk_document(
        make_document(make_two_section_page())
    )

    for previous, current in zip(
        result.chunks,
        result.chunks[1:],
    ):

        if previous.section == current.section:

            assert (
                previous.end_token
                - current.start_token
                == 2
            )


def test_no_overlap_between_sections(chunker):

    result = chunker.chunk_document(
        make_document(make_two_section_page())
    )

    for previous, current in zip(
        result.chunks,
        result.chunks[1:],
    ):

        if previous.section != current.section:

            assert (
                previous.end_token
                == current.start_token
            )


def test_section_metadata_preserved(chunker):

    page = make_two_section_page()

    result = chunker.chunk_document(
        make_document(page)
    )

    for chunk in result.chunks:

        expected = (
            page.sections[0].section
            if chunk.start_token < 12
            else page.sections[1].section
        )

        assert chunk.section == expected


def test_short_section_preserved(chunker):

    text = "Results"

    page = make_page(
        text,
        [
            PageSection(
                start_char=0,
                end_char=len(text),
                section=make_section(
                    title="Results",
                    section_type="results",
                ),
            )
        ],
    )

    result = chunker.chunk_document(
        make_document(page)
    )

    assert result.total_chunks == 1
    assert result.chunks[0].text == text
    assert result.chunks[0].token_count == 1


def test_unassigned_content_preserved(chunker):

    text = "Paper title\nIntroduction body"

    boundary = len("Paper title\n")

    page = make_page(
        text,
        [
            PageSection(
                start_char=0,
                end_char=boundary,
                section=None,
            ),
            PageSection(
                start_char=boundary,
                end_char=len(text),
                section=make_section(),
            ),
        ],
    )

    result = chunker.chunk_document(
        make_document(page)
    )

    assert result.total_chunks == 2
    assert result.chunks[0].section is None
    assert result.chunks[0].text == "Paper title"

    assert (
        result.chunks[1].section.title
        == "Introduction"
    )


def test_legacy_document_compatibility(chunker):

    page = make_page(
        "one two three four five six seven eight"
    )

    result = chunker.chunk_document(
        make_document(page)
    )

    assert result.total_chunks == 2

    assert all(
        chunk.section is None
        for chunk in result.chunks
    )

    assert [
        (chunk.start_token, chunk.end_token)
        for chunk in result.chunks
    ] == [(0, 5), (3, 8)]


def test_deterministic_chunking(chunker):

    document = make_document(
        make_two_section_page()
    )

    first = chunker.chunk_document(document)
    second = chunker.chunk_document(document)

    assert first == second


def test_unique_chunk_ids(chunker):

    result = chunker.chunk_document(
        make_document(make_two_section_page())
    )

    assert len({
        chunk.chunk_id
        for chunk in result.chunks
    }) == result.total_chunks


def test_sequential_chunk_indices(chunker):

    result = chunker.chunk_document(
        make_document(make_two_section_page())
    )

    assert [
        chunk.chunk_index
        for chunk in result.chunks
    ] == list(range(result.total_chunks))


def test_blank_page(chunker):

    result = chunker.chunk_document(
        make_document(make_page(""))
    )

    assert result.total_chunks == 0


def test_whitespace_only_segment(chunker):

    text = "   \nMethods"

    page = make_page(
        text,
        [
            PageSection(
                start_char=0,
                end_char=4,
                section=None,
            ),
            PageSection(
                start_char=4,
                end_char=len(text),
                section=make_section(
                    title="Methods",
                    section_type="methodology",
                ),
            ),
        ],
    )

    result = chunker.chunk_document(
        make_document(page)
    )

    assert result.total_chunks == 1
    assert result.chunks[0].text == "Methods"


def test_cross_page_section_metadata(chunker):

    section = make_section(start_page=1)

    pages = []

    for page_number in (1, 2):

        text = f"content on page {page_number}"

        pages.append(
            make_page(
                text,
                [
                    PageSection(
                        start_char=0,
                        end_char=len(text),
                        section=section,
                    )
                ],
                page_number=page_number,
            )
        )

    result = chunker.chunk_document(
        make_document(*pages)
    )

    assert result.total_chunks == 2

    assert result.chunks[1].page_number == 2
    assert result.chunks[1].section.start_page == 1


def test_token_crossing_boundary_rejected(chunker):

    page = make_page(
        "research",
        [
            PageSection(
                start_char=0,
                end_char=4,
                section=None,
            ),
            PageSection(
                start_char=4,
                end_char=8,
                section=make_section(),
            ),
        ],
    )

    with pytest.raises(
        ValueError,
        match="Token crosses a section boundary",
    ):

        chunker.chunk_document(
            make_document(page)
        )


@pytest.mark.parametrize(
    "boundaries",
    [
        [(1, 8)],
        [(0, 3), (4, 8)],
        [(0, 5), (4, 8)],
        [(0, 7)],
        [(0, 9)],
    ],
)
def test_invalid_section_partition(
    chunker,
    boundaries,
):

    page = make_page("one two.")

    # Bypass model validation to exercise the
    # chunker's own defensive validation.
    page = page.model_copy(
        update={
            "sections": [
                PageSection(
                    start_char=start,
                    end_char=end,
                    section=None,
                )
                for start, end in boundaries
            ]
        }
    )

    with pytest.raises(ValueError):

        chunker.chunk_document(
            make_document(page)
        )


def test_future_section_start_rejected(chunker):

    text = "Methods"

    page = make_page(text)

    page = page.model_copy(
        update={
            "sections": [
                PageSection(
                    start_char=0,
                    end_char=len(text),
                    section=make_section(
                        start_page=2
                    ),
                )
            ]
        }
    )

    with pytest.raises(
        ValueError,
        match="future page",
    ):

        chunker.chunk_document(
            make_document(page)
        )


def test_invalid_tokenizer_offsets(chunker):

    page = make_two_section_page()

    with pytest.raises(
        ValueError,
        match="Invalid tokenizer character offsets",
    ):

        chunker.build_token_ranges(
            page,
            [(-1, 3)],
        )


def test_mismatched_token_ids_and_offsets():

    class InvalidTokenizer:

        def __call__(self, text, **kwargs):

            return {
                "input_ids": [1, 2],
                "offset_mapping": [(0, 3)],
            }

    chunker = DocumentChunker(
        chunk_size=5,
        chunk_overlap=2,
        tokenizer=InvalidTokenizer(),
    )

    with pytest.raises(
        ValueError,
        match="Token IDs and offsets do not match",
    ):

        chunker.chunk_document(
            make_document(make_page("one two"))
        )
