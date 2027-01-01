from typing import ClassVar
from xml.etree.ElementTree import Element, ParseError

from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException
from pydantic import ValidationError

from app.discovery.identifiers import ArxivIdentifier
from app.models.discovery import (
    ResearchAuthor,
    ResearchPaper,
    ResearchSearchRequest,
    ResearchSearchResponse,
)


class ArxivParseError(ValueError):
    """Raised when an arXiv response cannot be parsed."""


class ArxivAtomParser:
    NAMESPACES: ClassVar[dict[str, str]] = {
        "atom": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
        "opensearch": ("http://a9.com/-/spec/opensearch/1.1/"),
    }

    MAX_RESPONSE_BYTES = 5 * 1024 * 1024

    @classmethod
    def optional_text(
        cls,
        element: Element,
        path: str,
    ) -> str | None:
        value = element.findtext(
            path,
            namespaces=cls.NAMESPACES,
        )

        if value is None:
            return None

        normalized = " ".join(value.split())

        return normalized or None

    @classmethod
    def required_text(
        cls,
        element: Element,
        path: str,
    ) -> str:
        value = cls.optional_text(element, path)

        if value is None:
            raise ArxivParseError(f"Missing required Atom field: {path}")

        return value

    @classmethod
    def parse_author(
        cls,
        element: Element,
    ) -> ResearchAuthor:
        name = cls.required_text(
            element,
            "atom:name",
        )

        affiliations = []

        for affiliation in element.findall(
            "arxiv:affiliation",
            cls.NAMESPACES,
        ):
            value = " ".join((affiliation.text or "").split())

            if value and value not in affiliations:
                affiliations.append(value)

        return ResearchAuthor(
            name=name,
            affiliations=affiliations,
        )

    @classmethod
    def parse_entry(
        cls,
        entry: Element,
    ) -> ResearchPaper:
        identifier = ArxivIdentifier.normalize(cls.required_text(entry, "atom:id"))

        authors = [
            cls.parse_author(author)
            for author in entry.findall(
                "atom:author",
                cls.NAMESPACES,
            )
        ]

        categories = []

        for category in entry.findall(
            "atom:category",
            cls.NAMESPACES,
        ):
            term = category.get("term", "").strip()

            if term and term not in categories:
                categories.append(term)

        primary = entry.find(
            "arxiv:primary_category",
            cls.NAMESPACES,
        )

        primary_category = (
            primary.get("term", "").strip() or None if primary is not None else None
        )

        return ResearchPaper(
            arxiv_id=identifier,
            title=cls.required_text(
                entry,
                "atom:title",
            ),
            abstract=cls.required_text(
                entry,
                "atom:summary",
            ),
            authors=authors,
            published_at=cls.required_text(
                entry,
                "atom:published",
            ),
            updated_at=cls.required_text(
                entry,
                "atom:updated",
            ),
            categories=categories,
            primary_category=primary_category,
            abstract_url=ArxivIdentifier.abstract_url(identifier),
            pdf_url=ArxivIdentifier.pdf_url(identifier),
            doi=cls.optional_text(
                entry,
                "arxiv:doi",
            ),
            journal_reference=cls.optional_text(
                entry,
                "arxiv:journal_ref",
            ),
            comment=cls.optional_text(
                entry,
                "arxiv:comment",
            ),
        )

    @classmethod
    def parse(
        cls,
        content: bytes,
        request: ResearchSearchRequest,
        search_time_ms: float = 0.0,
    ) -> ResearchSearchResponse:
        if not content or not content.strip():
            raise ArxivParseError("Empty arXiv response.")

        if len(content) > cls.MAX_RESPONSE_BYTES:
            raise ArxivParseError("arXiv response exceeds size limit.")

        try:
            root = ElementTree.fromstring(
                content,
                forbid_dtd=True,
                forbid_entities=True,
                forbid_external=True,
            )
        except (ParseError, DefusedXmlException) as exc:
            raise ArxivParseError("Invalid or unsafe Atom XML.") from exc

        if root.tag != (f"{{{cls.NAMESPACES['atom']}}}feed"):
            raise ArxivParseError("Expected an Atom feed.")

        try:
            total_results = int(
                cls.required_text(
                    root,
                    "opensearch:totalResults",
                )
            )

            start = int(
                cls.required_text(
                    root,
                    "opensearch:startIndex",
                )
            )

            if start != request.start:
                raise ArxivParseError("arXiv pagination does not match request.")

            entries = root.findall(
                "atom:entry",
                cls.NAMESPACES,
            )

            if len(entries) > request.max_results:
                raise ArxivParseError("Too many entries in arXiv response.")

            papers = [cls.parse_entry(entry) for entry in entries]

            return ResearchSearchResponse(
                query=request.query,
                total_results=total_results,
                start=start,
                max_results=request.max_results,
                returned_results=len(papers),
                papers=papers,
                search_time_ms=search_time_ms,
                cached=False,
            )

        except ArxivParseError:
            raise

        except (ValidationError, ValueError) as exc:
            raise ArxivParseError("Invalid arXiv research metadata.") from exc
