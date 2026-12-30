import pytest

from app.ingestion.chunker import DocumentChunker
from app.models.document import (
    DocumentMetadata,
    PageContent,
    ParsedDocument,
)


def make_document(text: str) -> ParsedDocument:
    return ParsedDocument(
        document_id="test-document",
        filename="research.pdf",
        metadata=DocumentMetadata(),
        page_count=1,
        total_characters=len(text),
        total_words=len(text.split()),
        total_images=0,
        pages=[
            PageContent(
                page_number=1,
                text=text,
                character_count=len(text),
                word_count=len(text.split()),
                image_count=0,
            )
        ],
    )


@pytest.fixture
def chunker():
    return DocumentChunker(
        chunk_size=20,
        chunk_overlap=5,
    )


def test_short_document(chunker):
    document = make_document("ResearchLens AI processes research papers.")

    result = chunker.chunk_document(document)

    assert result.total_chunks == 1
    assert result.chunks[0].text == ("ResearchLens AI processes research papers.")


def test_long_document(chunker):
    document = make_document("Machine learning improves research. " * 100)

    result = chunker.chunk_document(document)

    assert result.total_chunks > 1

    assert all(chunk.token_count <= 20 for chunk in result.chunks)


def test_chunk_overlap(chunker):
    document = make_document("Artificial intelligence supports research. " * 30)

    result = chunker.chunk_document(document)

    first = result.chunks[0]
    second = result.chunks[1]

    assert first.end_token - second.start_token == 5


def test_page_metadata(chunker):
    document = make_document("Research paper content.")

    result = chunker.chunk_document(document)

    chunk = result.chunks[0]

    assert chunk.page_number == 1
    assert chunk.document_id == document.document_id
    assert chunk.filename == document.filename


def test_empty_document(chunker):
    document = make_document("")

    result = chunker.chunk_document(document)

    assert result.total_chunks == 0
    assert result.chunks == []


def test_deterministic_chunk_ids(chunker):
    document = make_document("ResearchLens AI uses retrieval. " * 20)

    first = chunker.chunk_document(document)
    second = chunker.chunk_document(document)

    assert [chunk.chunk_id for chunk in first.chunks] == [
        chunk.chunk_id for chunk in second.chunks
    ]


def test_invalid_chunk_configuration():
    with pytest.raises(ValueError):
        DocumentChunker(
            chunk_size=20,
            chunk_overlap=20,
        )


def test_unique_chunk_ids(chunker):
    document = make_document("Deep learning research. " * 100)

    result = chunker.chunk_document(document)

    ids = [chunk.chunk_id for chunk in result.chunks]

    assert len(ids) == len(set(ids))


def test_multiple_pages(chunker):
    document = make_document("First page content.")

    document.pages.append(
        PageContent(
            page_number=2,
            text="Second page content.",
            character_count=20,
            word_count=3,
            image_count=0,
        )
    )

    document.page_count = 2

    result = chunker.chunk_document(document)

    assert result.total_chunks == 2
    assert result.chunks[0].page_number == 1
    assert result.chunks[1].page_number == 2
    assert result.chunks[1].chunk_index == 1
