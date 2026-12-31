import hashlib
from functools import lru_cache

from transformers import AutoTokenizer

from app.core.config import settings
from app.models.chunk import ChunkingResult, DocumentChunk
from app.models.document import PageContent, ParsedDocument
from app.models.section import SectionMetadata


@lru_cache(maxsize=1)
def get_tokenizer():
    return AutoTokenizer.from_pretrained(
        settings.EMBEDDING_MODEL,
        use_fast=True,
    )


class DocumentChunker:

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        tokenizer=None,
    ):
        self.chunk_size = (
            chunk_size
            if chunk_size is not None
            else settings.CHUNK_SIZE
        )

        self.chunk_overlap = (
            chunk_overlap
            if chunk_overlap is not None
            else settings.CHUNK_OVERLAP
        )

        if self.chunk_size <= 0:
            raise ValueError(
                "Chunk size must be positive."
            )

        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError(
                "Chunk overlap must be non-negative "
                "and smaller than chunk size."
            )

        self.tokenizer = (
            tokenizer
            if tokenizer is not None
            else get_tokenizer()
        )

    def generate_chunk_id(
        self,
        document_id: str,
        page_number: int,
        start_token: int,
        end_token: int,
        text: str,
    ) -> str:

        value = (
            f"{document_id}:{page_number}:"
            f"{start_token}:{end_token}:{text}"
        )

        return hashlib.sha256(
            value.encode("utf-8")
        ).hexdigest()

    @staticmethod
    def build_token_ranges(
        page: PageContent,
        offsets: list[tuple[int, int]],
    ) -> list[
        tuple[int, int, SectionMetadata | None]
    ]:

        if not page.sections:
            if not offsets:
                return []

            return [(0, len(offsets), None)]

        # Validate that sections partition the page.
        cursor = 0

        for segment in page.sections:

            if segment.start_char != cursor:
                raise ValueError(
                    "Page sections must be contiguous "
                    "and non-overlapping."
                )

            if not (
                segment.start_char
                < segment.end_char
                <= len(page.text)
            ):
                raise ValueError(
                    "Invalid page section boundaries."
                )

            if (
                segment.section is not None
                and segment.section.start_page
                > page.page_number
            ):
                raise ValueError(
                    "Section cannot begin on a future page."
                )

            cursor = segment.end_char

        if cursor != len(page.text):
            raise ValueError(
                "Page sections must cover the entire page."
            )

        ranges = []
        token_index = 0

        for segment in page.sections:

            start_token = token_index

            while token_index < len(offsets):

                char_start, char_end = offsets[token_index]

                if not (
                    0 <= char_start
                    < char_end
                    <= len(page.text)
                ):
                    raise ValueError(
                        "Invalid tokenizer character offsets."
                    )

                if char_start >= segment.end_char:
                    break

                if (
                    char_start < segment.start_char
                    or char_end > segment.end_char
                ):
                    raise ValueError(
                        "Token crosses a section boundary."
                    )

                token_index += 1

            if token_index > start_token:

                ranges.append(
                    (
                        start_token,
                        token_index,
                        segment.section,
                    )
                )

        if token_index != len(offsets):
            raise ValueError(
                "Some tokens were not assigned "
                "to a section."
            )

        return ranges

    def chunk_document(
        self,
        document: ParsedDocument,
    ) -> ChunkingResult:

        chunks = []

        stride = (
            self.chunk_size - self.chunk_overlap
        )

        for page in document.pages:

            if not page.text.strip():
                continue

            encoded = self.tokenizer(
                page.text,
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=False,
                verbose=False,
            )

            token_ids = encoded["input_ids"]
            offsets = encoded["offset_mapping"]

            if len(token_ids) != len(offsets):
                raise ValueError(
                    "Token IDs and offsets do not match."
                )

            ranges = self.build_token_ranges(
                page=page,
                offsets=offsets,
            )

            for range_start, range_end, section in ranges:

                start = range_start

                while start < range_end:

                    end = min(
                        start + self.chunk_size,
                        range_end,
                    )

                    char_start = offsets[start][0]
                    char_end = offsets[end - 1][1]

                    text = page.text[
                        char_start:char_end
                    ].strip()

                    if text:

                        chunk_id = self.generate_chunk_id(
                            document_id=document.document_id,
                            page_number=page.page_number,
                            start_token=start,
                            end_token=end,
                            text=text,
                        )

                        chunks.append(
                            DocumentChunk(
                                chunk_id=chunk_id,
                                document_id=document.document_id,
                                filename=document.filename,
                                page_number=page.page_number,
                                chunk_index=len(chunks),
                                text=text,
                                token_count=end - start,
                                character_count=len(text),
                                start_token=start,
                                end_token=end,
                                section=section,
                            )
                        )

                    if end == range_end:
                        break

                    start += stride

        return ChunkingResult(
            document_id=document.document_id,
            filename=document.filename,
            total_chunks=len(chunks),
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            chunks=chunks,
        )
