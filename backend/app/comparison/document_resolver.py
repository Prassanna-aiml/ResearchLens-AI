import re

from qdrant_client import models

from app.models.comparison import ComparisonPaper
from app.retrieval.vector_store import VectorStore


class DocumentResolutionError(ValueError):
    """Base exception for document identity resolution."""


class InvalidDocumentSelectionError(DocumentResolutionError):
    """The selected document identifiers are invalid."""


class DocumentNotFoundError(DocumentResolutionError):
    """A selected document has no indexed text chunks."""

    def __init__(self, document_id: str):
        self.document_id = document_id
        super().__init__(f"No indexed text found for document: {document_id}")


class DocumentMetadataError(DocumentResolutionError):
    """Indexed document metadata is missing or inconsistent."""


class DocumentIdentityResolver:
    """Resolve selected research papers using indexed text metadata."""

    DOCUMENT_ID_PATTERN = re.compile(r"[a-f0-9]{64}")
    MIN_PAPERS = 2
    MAX_PAPERS = 5
    SCROLL_BATCH_SIZE = 256
    MAX_FILENAME_LENGTH = 1024

    def __init__(
        self,
        vector_store: VectorStore | None = None,
    ):
        self.vector_store = vector_store if vector_store is not None else VectorStore()

    @classmethod
    def validate_document_id(cls, document_id: str) -> str:
        if not isinstance(document_id, str):
            raise InvalidDocumentSelectionError("Document identifiers must be strings.")

        normalized = document_id.strip()

        if not cls.DOCUMENT_ID_PATTERN.fullmatch(normalized):
            raise InvalidDocumentSelectionError("Invalid SHA-256 document identifier.")

        return normalized

    @classmethod
    def validate_selection(
        cls,
        document_ids: list[str],
    ) -> list[str]:
        if not isinstance(document_ids, list):
            raise InvalidDocumentSelectionError("Document selection must be a list.")

        if not cls.MIN_PAPERS <= len(document_ids) <= cls.MAX_PAPERS:
            raise InvalidDocumentSelectionError(
                "Comparison requires between two and five papers."
            )

        normalized = [
            cls.validate_document_id(document_id) for document_id in document_ids
        ]

        if len(normalized) != len(set(normalized)):
            raise InvalidDocumentSelectionError(
                "Comparison requires distinct document IDs."
            )

        return normalized

    @staticmethod
    def build_document_filter(
        document_id: str,
    ) -> models.Filter:
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(
                        value=document_id,
                    ),
                )
            ]
        )

    def resolve_document(
        self,
        document_id: str,
    ) -> ComparisonPaper:
        document_id = self.validate_document_id(document_id)

        indexed_chunks = self.vector_store.count_document_points(document_id)

        if indexed_chunks == 0:
            raise DocumentNotFoundError(document_id)

        if indexed_chunks < 0:
            raise DocumentMetadataError("Invalid indexed chunk count.")

        document_filter = self.build_document_filter(document_id)

        filenames: set[str] = set()
        seen_points: set[str] = set()
        seen_offsets: set[str] = set()

        offset = None

        while True:
            records, next_offset = self.vector_store.client.scroll(
                collection_name=self.vector_store.collection_name,
                scroll_filter=document_filter,
                limit=self.SCROLL_BATCH_SIZE,
                offset=offset,
                with_payload=["document_id", "filename"],
                with_vectors=False,
            )

            for record in records:
                point_id = str(record.id)

                if point_id in seen_points:
                    raise DocumentMetadataError("Duplicate indexed point encountered.")

                seen_points.add(point_id)

                payload = record.payload or {}

                if payload.get("document_id") != document_id:
                    raise DocumentMetadataError("Indexed document identity mismatch.")

                filename = payload.get("filename")

                if (
                    not isinstance(filename, str)
                    or not filename.strip()
                    or len(filename) > self.MAX_FILENAME_LENGTH
                ):
                    raise DocumentMetadataError("Indexed document filename is invalid.")

                filenames.add(filename)

                if len(filenames) > 1:
                    raise DocumentMetadataError(
                        "Inconsistent filenames for indexed document."
                    )

            if len(seen_points) > indexed_chunks:
                raise DocumentMetadataError(
                    "Indexed chunk count changed during resolution."
                )

            if next_offset is None:
                break

            offset_key = str(next_offset)

            if not records or offset_key in seen_offsets:
                raise DocumentMetadataError("Invalid metadata pagination.")

            seen_offsets.add(offset_key)
            offset = next_offset

        if len(seen_points) != indexed_chunks:
            raise DocumentMetadataError(
                "Indexed chunk count changed during resolution."
            )

        if not filenames:
            raise DocumentMetadataError("Indexed document metadata is unavailable.")

        return ComparisonPaper(
            document_id=document_id,
            filename=next(iter(filenames)),
            indexed_chunks=indexed_chunks,
        )

    def resolve(
        self,
        document_ids: list[str],
    ) -> list[ComparisonPaper]:
        normalized = self.validate_selection(document_ids)

        return [self.resolve_document(document_id) for document_id in normalized]
