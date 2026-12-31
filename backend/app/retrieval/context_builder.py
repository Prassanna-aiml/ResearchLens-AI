import json

from app.core.config import settings
from app.models.rag import RAGSource
from app.models.retrieval import RetrievedChunk


class ContextBuilder:
    def __init__(
        self,
        max_context_chars: int | None = None,
    ):
        self.max_context_chars = (
            max_context_chars
            if max_context_chars is not None
            else settings.RAG_MAX_CONTEXT_CHARS
        )

        if self.max_context_chars <= 0:
            raise ValueError("Context limit must be positive.")

    def build(
        self,
        chunks: list[RetrievedChunk],
    ) -> tuple[str, list[RAGSource]]:
        sources = []
        context_blocks = []
        used_characters = 0

        for chunk in chunks:
            source_id = len(sources) + 1

            evidence = {
                "source_id": source_id,
                "filename": chunk.filename,
                "page": chunk.page_number,
                "text": chunk.text,
            }

            if chunk.section is not None:
                evidence["section"] = {
                    "title": chunk.section.title,
                    "number": chunk.section.number,
                    "section_type": chunk.section.section_type.value,
                    "path": chunk.section.path,
                }

            block = json.dumps(
                evidence,
                ensure_ascii=False,
            )

            block_size = len(block) + 2

            if used_characters + block_size > self.max_context_chars:
                continue

            source = RAGSource(
                source_id=source_id,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                filename=chunk.filename,
                page_number=chunk.page_number,
                text=chunk.text,
                score=chunk.score,
                citation=chunk.citation,
                provenance=chunk.provenance,
                section=chunk.section,
            )

            sources.append(source)
            context_blocks.append(block)

            used_characters += block_size

        return "\n\n".join(context_blocks), sources
