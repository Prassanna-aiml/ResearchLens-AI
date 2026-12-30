import hashlib
from functools import lru_cache

from transformers import AutoTokenizer

from app.core.config import settings
from app.models.chunk import (
    ChunkingResult,
    DocumentChunk,
)
from app.models.document import ParsedDocument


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
        self.chunk_size = settings.CHUNK_SIZE if chunk_size is None else chunk_size

        self.chunk_overlap = (
            settings.CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap
        )

        if self.chunk_size <= 0:
            raise ValueError("Chunk size must be positive.")

        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError(
                "Chunk overlap must be non-negative and smaller than chunk size."
            )

        self.tokenizer = tokenizer if tokenizer is not None else get_tokenizer()

    def generate_chunk_id(
        self,
        document_id: str,
        page_number: int,
        start_token: int,
        end_token: int,
        text: str,
    ) -> str:
        content = f"{document_id}:{page_number}:{start_token}:{end_token}:{text}"

        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def chunk_document(
        self,
        document: ParsedDocument,
    ) -> ChunkingResult:
        chunks = []

        stride = self.chunk_size - self.chunk_overlap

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

            start = 0

            while start < len(token_ids):
                end = min(
                    start + self.chunk_size,
                    len(token_ids),
                )

                char_start = offsets[start][0]
                char_end = offsets[end - 1][1]

                text = page.text[char_start:char_end].strip()

                if text:
                    chunk_id = self.generate_chunk_id(
                        document.document_id,
                        page.page_number,
                        start,
                        end,
                        text,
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
                        )
                    )

                if end == len(token_ids):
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
