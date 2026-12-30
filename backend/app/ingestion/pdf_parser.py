import pymupdf

from app.core.config import settings
from app.models.document import (
    DocumentMetadata,
    PageContent,
    ParsedDocument,
)


class PDFParserError(Exception):
    """Raised when a PDF cannot be processed."""


class PDFParser:
    def parse(
        self,
        file_bytes: bytes,
        document_id: str,
        filename: str,
    ) -> ParsedDocument:
        try:
            with pymupdf.open(
                stream=file_bytes,
                filetype="pdf",
            ) as document:
                if not document.is_pdf:
                    raise PDFParserError("Invalid PDF document.")

                if document.needs_pass:
                    raise PDFParserError("Password-protected PDFs are not supported.")

                if document.page_count == 0:
                    raise PDFParserError("PDF contains no pages.")

                if document.page_count > settings.MAX_PDF_PAGES:
                    raise PDFParserError("PDF exceeds the maximum page limit.")

                raw_metadata = document.metadata or {}

                metadata = DocumentMetadata(
                    title=raw_metadata.get("title") or "",
                    author=raw_metadata.get("author") or "",
                    subject=raw_metadata.get("subject") or "",
                    keywords=raw_metadata.get("keywords") or "",
                    creation_date=(raw_metadata.get("creationDate") or ""),
                )

                pages = []

                for page_index, page in enumerate(document):
                    text = page.get_text(
                        "text",
                        sort=True,
                    ).strip()

                    images = page.get_images(full=True)

                    pages.append(
                        PageContent(
                            page_number=page_index + 1,
                            text=text,
                            character_count=len(text),
                            word_count=len(text.split()),
                            image_count=len(images),
                        )
                    )

                return ParsedDocument(
                    document_id=document_id,
                    filename=filename,
                    metadata=metadata,
                    page_count=document.page_count,
                    total_characters=sum(page.character_count for page in pages),
                    total_words=sum(page.word_count for page in pages),
                    total_images=sum(page.image_count for page in pages),
                    pages=pages,
                )

        except PDFParserError:
            raise

        except Exception as exc:
            raise PDFParserError("Unable to process the PDF document.") from exc
