import re
import unicodedata
from dataclasses import dataclass
from enum import Enum

from app.models.document import ParsedDocument
from app.models.section import SectionMetadata
from app.models.visual import VisualAsset


class SectionAssociationMethod(str, Enum):
    EXACT_CAPTION = "exact_caption"
    CAPTION_LABEL = "caption_label"
    SINGLE_PAGE_SECTION = "single_page_section"
    AMBIGUOUS = "ambiguous"
    UNMATCHED = "unmatched"


@dataclass(frozen=True)
class SectionAssociation:
    asset_id: str
    section: SectionMetadata | None
    method: SectionAssociationMethod


class VisualSectionAssociator:
    @staticmethod
    def normalize(text: str) -> str:
        return " ".join(
            unicodedata.normalize(
                "NFKC", text
            ).casefold().split()
        )

    @staticmethod
    def build_label_pattern(
        label: str,
    ) -> re.Pattern | None:
        match = re.fullmatch(
            r"(figure|fig\.?|table)\s+"
            r"([a-z]?\d+(?:[.\-]\d+)*[a-z]?)",
            label.strip(),
            flags=re.IGNORECASE,
        )

        if match is None:
            return None

        kind = match.group(1).casefold()

        kind_pattern = (
            r"(?:figure|fig\.?)"
            if kind.startswith("fig")
            else r"table"
        )

        identifier = re.escape(
            match.group(2).casefold()
        )

        return re.compile(
            rf"(?<!\w){kind_pattern}\s+"
            rf"{identifier}\s*[:.\-–—]"
            rf"(?=\s|$)"
        )

    @staticmethod
    def validate_identity(
        asset: VisualAsset,
        document: ParsedDocument,
    ) -> None:
        if asset.document_id != document.document_id:
            raise ValueError(
                "Visual asset document ID mismatch."
            )

        if asset.filename != document.filename:
            raise ValueError(
                "Visual asset filename mismatch."
            )

        if asset.page_number > document.page_count:
            raise ValueError(
                "Visual asset page is outside document."
            )

    def associate(
        self,
        asset: VisualAsset,
        document: ParsedDocument,
    ) -> SectionAssociation:
        self.validate_identity(
            asset,
            document,
        )

        pages = [
            page
            for page in document.pages
            if page.page_number == asset.page_number
        ]

        if len(pages) != 1:
            raise ValueError(
                "Expected exactly one matching page."
            )

        page = pages[0]

        exact_candidates = []
        label_candidates = []

        normalized_caption = self.normalize(
            asset.caption
        )

        label_pattern = self.build_label_pattern(
            asset.label
        )

        cursor = 0

        for segment in page.sections:
            if (
                segment.start_char != cursor
                or segment.end_char
                <= segment.start_char
                or segment.end_char > len(page.text)
            ):
                raise ValueError(
                    "Invalid page section boundaries."
                )

            cursor = segment.end_char

            if (
                segment.section is not None
                and segment.section.start_page
                > asset.page_number
            ):
                raise ValueError(
                    "Section starts after visual page."
                )

            text = self.normalize(
                page.text[
                    segment.start_char:
                    segment.end_char
                ]
            )

            if (
                normalized_caption
                and normalized_caption in text
            ):
                exact_candidates.append(segment)

            if (
                label_pattern is not None
                and label_pattern.search(text)
            ):
                label_candidates.append(segment)

        if page.sections and cursor != len(page.text):
            raise ValueError(
                "Page sections do not cover page text."
            )

        if len(exact_candidates) == 1:
            return SectionAssociation(
                asset_id=asset.asset_id,
                section=exact_candidates[0].section,
                method=(
                    SectionAssociationMethod.EXACT_CAPTION
                ),
            )

        if len(exact_candidates) > 1:
            return SectionAssociation(
                asset_id=asset.asset_id,
                section=None,
                method=SectionAssociationMethod.AMBIGUOUS,
            )

        if len(label_candidates) == 1:
            return SectionAssociation(
                asset_id=asset.asset_id,
                section=label_candidates[0].section,
                method=(
                    SectionAssociationMethod.CAPTION_LABEL
                ),
            )

        if len(label_candidates) > 1:
            return SectionAssociation(
                asset_id=asset.asset_id,
                section=None,
                method=SectionAssociationMethod.AMBIGUOUS,
            )

        # Fall back only when every segment belongs
        # to the same known section.
        sections = [
            segment.section
            for segment in page.sections
        ]

        if (
            sections
            and sections[0] is not None
            and all(
                section == sections[0]
                for section in sections
            )
        ):
            return SectionAssociation(
                asset_id=asset.asset_id,
                section=sections[0],
                method=(
                    SectionAssociationMethod
                    .SINGLE_PAGE_SECTION
                ),
            )

        return SectionAssociation(
            asset_id=asset.asset_id,
            section=None,
            method=SectionAssociationMethod.UNMATCHED,
        )

    def associate_all(
        self,
        assets: list[VisualAsset],
        document: ParsedDocument,
    ) -> dict[str, SectionAssociation]:
        associations = {}

        for asset in assets:
            if asset.asset_id in associations:
                raise ValueError(
                    "Duplicate visual asset ID."
                )

            associations[asset.asset_id] = (
                self.associate(asset, document)
            )

        return associations

    @staticmethod
    def enrich_asset(
        asset: VisualAsset,
        association: SectionAssociation,
    ) -> VisualAsset:
        if asset.asset_id != association.asset_id:
            raise ValueError(
                "Section association asset ID mismatch."
            )

        payload = asset.model_dump()

        payload["section"] = (
            association.section.model_dump()
            if association.section is not None
            else None
        )

        return VisualAsset.model_validate(payload)
