import pymupdf

from app.core.config import settings
from app.ingestion.section_detector import SectionDetector
from app.ingestion.section_tracker import SectionTracker
from app.models.document import (
    DocumentMetadata,
    PageContent,
    ParsedDocument,
)
from app.models.section import PageSection, SectionMetadata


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
                    raise PDFParserError(
                        "Invalid PDF document."
                    )

                if document.needs_pass:
                    raise PDFParserError(
                        "Password-protected PDFs "
                        "are not supported."
                    )

                if document.page_count == 0:
                    raise PDFParserError(
                        "PDF contains no pages."
                    )

                if (
                    document.page_count
                    > settings.MAX_PDF_PAGES
                ):
                    raise PDFParserError(
                        "PDF exceeds the maximum page limit."
                    )

                raw_metadata = document.metadata or {}

                metadata = DocumentMetadata(
                    title=raw_metadata.get("title") or "",
                    author=raw_metadata.get("author") or "",
                    subject=raw_metadata.get("subject") or "",
                    keywords=raw_metadata.get("keywords") or "",
                    creation_date=(
                        raw_metadata.get("creationDate")
                        or ""
                    ),
                )

                # Create independent state for each document.
                detector = SectionDetector()
                tracker = SectionTracker()

                # First pass: analyze document typography.
                page_lines = [
                    detector.extract_lines(page)
                    for page in document
                ]

                body_font_size = detector.estimate_body_font(
                    [
                        line
                        for lines in page_lines
                        for line in lines
                    ]
                )

                outline = detector.extract_outline(
                    document
                )

                pages = []

                # Second pass: preserve text and detect sections.
                for index, page in enumerate(document):

                    page_number = index + 1

                    text = page.get_text(
                        "text",
                        sort=True,
                    ).strip()

                    images = page.get_images(full=True)

                    headings = detector.detect_page(
                        page_number=page_number,
                        text=text,
                        lines=page_lines[index],
                        outline=outline,
                        body_font_size=body_font_size,
                        document_title=metadata.title,
                    )

                    segments = tracker.segment_page(
                        page_number=page_number,
                        text=text,
                        headings=headings,
                    )

                    page_sections = []

                    for segment in segments:

                        section_metadata = None

                        if segment.section is not None:

                            context = segment.section

                            section_metadata = SectionMetadata(
                                title=context.title,
                                number=context.number,
                                level=context.level,
                                section_type=context.section_type,
                                path=list(context.path),
                                start_page=context.start_page,
                                detection_method=(
                                    context.detection_method
                                ),
                            )

                        page_sections.append(
                            PageSection(
                                start_char=segment.start_char,
                                end_char=segment.end_char,
                                section=section_metadata,
                            )
                        )

                    pages.append(
                        PageContent(
                            page_number=page_number,
                            text=text,
                            character_count=len(text),
                            word_count=len(text.split()),
                            image_count=len(images),
                            sections=page_sections,
                        )
                    )

                return ParsedDocument(
                    document_id=document_id,
                    filename=filename,
                    metadata=metadata,
                    page_count=document.page_count,
                    total_characters=sum(
                        page.character_count
                        for page in pages
                    ),
                    total_words=sum(
                        page.word_count
                        for page in pages
                    ),
                    total_images=sum(
                        page.image_count
                        for page in pages
                    ),
                    pages=pages,
                )

        except PDFParserError:
            raise

        except Exception as exc:
            raise PDFParserError(
                "Unable to process the PDF document."
            ) from exc
