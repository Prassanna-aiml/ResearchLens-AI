import math
import re
import unicodedata
from dataclasses import dataclass

import pymupdf

from app.models.visual import BoundingBox, VisualType

CAPTION_PATTERN = re.compile(
    r"^\s*(Figure|Fig\.?|Table)\s+"
    r"([A-Za-z]?\d+(?:[.\-]\d+)*[a-z]?)"
    r"\s*[:.\-–—]\s*(.*)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CaptionCandidate:
    page_number: int
    label: str
    caption: str
    visual_type: VisualType
    bbox: BoundingBox
    line_count: int
    font_size: float


@dataclass(frozen=True)
class CaptionLine:
    text: str
    bbox: pymupdf.Rect
    font_size: float


class CaptionDetector:
    def __init__(
        self,
        max_line_gap: float = 6.0,
        max_font_difference: float = 1.0,
        max_caption_lines: int = 20,
        max_caption_characters: int = 4000,
    ):
        for value in (
            max_line_gap,
            max_font_difference,
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    "Caption thresholds must be "
                    "finite and non-negative."
                )

        for value in (
            max_caption_lines,
            max_caption_characters,
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(
                    "Caption limits must be "
                    "positive integers."
                )

        self.max_line_gap = max_line_gap
        self.max_font_difference = max_font_difference
        self.max_caption_lines = max_caption_lines
        self.max_caption_characters = max_caption_characters

    @staticmethod
    def normalize_text(text: str) -> str:
        normalized = unicodedata.normalize(
            "NFC",
            text,
        )

        return " ".join(normalized.split())

    @staticmethod
    def parse_label(
        text: str,
    ) -> tuple[str, VisualType] | None:
        match = CAPTION_PATTERN.match(text)

        if match is None:
            return None

        prefix = match.group(1).casefold()
        identifier = match.group(2)

        if prefix == "table":
            return (
                f"Table {identifier}",
                VisualType.TABLE,
            )

        return (
            f"Figure {identifier}",
            VisualType.FIGURE,
        )

    def extract_lines(
        self,
        block: dict,
    ) -> list[CaptionLine]:
        lines = []

        for line in block.get("lines", []):
            direction = line.get(
                "dir",
                (1.0, 0.0),
            )

            if abs(direction[1]) > 0.1:
                continue

            spans = [
                span
                for span in line.get("spans", [])
                if span.get("text", "").strip()
            ]

            if not spans:
                continue

            text = self.normalize_text(
                "".join(
                    span.get("text", "")
                    for span in line.get("spans", [])
                )
            )

            if not text:
                continue

            rect = pymupdf.Rect(line["bbox"])

            if (
                not rect.is_valid
                or rect.is_empty
                or not all(
                    math.isfinite(value)
                    for value in rect
                )
            ):
                continue

            font_size = max(
                float(span.get("size", 0))
                for span in spans
            )

            if (
                not math.isfinite(font_size)
                or font_size <= 0
            ):
                continue

            lines.append(
                CaptionLine(
                    text=text,
                    bbox=rect,
                    font_size=font_size,
                )
            )

        return lines

    def is_continuation(
        self,
        previous: CaptionLine,
        current: CaptionLine,
        first: CaptionLine,
    ) -> bool:
        if self.parse_label(current.text) is not None:
            return False

        vertical_gap = (
            current.bbox.y0
            - previous.bbox.y1
        )

        if (
            vertical_gap < -2.0
            or vertical_gap > self.max_line_gap
        ):
            return False

        if abs(
            current.font_size - first.font_size
        ) > self.max_font_difference:
            return False

        horizontal_overlap = max(
            0.0,
            min(
                first.bbox.x1,
                current.bbox.x1,
            )
            - max(
                first.bbox.x0,
                current.bbox.x0,
            ),
        )

        return horizontal_overlap > 0

    def detect_page(
        self,
        page: pymupdf.Page,
        page_number: int,
    ) -> list[CaptionCandidate]:
        if page_number < 1:
            raise ValueError(
                "Page number must be positive."
            )

        blocks = page.get_text(
            "dict",
            flags=(
                pymupdf.TEXTFLAGS_DICT
                & ~pymupdf.TEXT_PRESERVE_IMAGES
            ),
            sort=True,
        )["blocks"]

        candidates = []
        seen = set()

        for block in blocks:
            if block.get("type") != 0:
                continue

            lines = self.extract_lines(block)

            if not lines:
                continue

            first = lines[0]
            parsed = self.parse_label(first.text)

            if parsed is None:
                continue

            label, visual_type = parsed

            accepted = [first]
            previous = first

            for current in lines[1:]:
                if len(accepted) >= self.max_caption_lines:
                    break

                if not self.is_continuation(
                    previous,
                    current,
                    first,
                ):
                    break

                accepted.append(current)
                previous = current

            caption = self.normalize_text(
                " ".join(
                    line.text
                    for line in accepted
                )
            )

            if len(caption) > self.max_caption_characters:
                continue

            match = CAPTION_PATTERN.match(caption)

            if (
                match is None
                or not match.group(3).strip()
            ):
                continue

            rect = pymupdf.Rect(first.bbox)

            for line in accepted[1:]:
                rect |= line.bbox

            # Convert to displayed page coordinates.
            rect = rect * page.rotation_matrix
            rect = rect & page.rect

            if rect.is_empty or not rect.is_valid:
                continue

            identity = (
                label.casefold(),
                caption,
                tuple(
                    round(value, 4)
                    for value in rect
                ),
            )

            if identity in seen:
                continue

            seen.add(identity)

            candidates.append(
                CaptionCandidate(
                    page_number=page_number,
                    label=label,
                    caption=caption,
                    visual_type=visual_type,
                    bbox=BoundingBox(
                        x0=rect.x0,
                        y0=rect.y0,
                        x1=rect.x1,
                        y1=rect.y1,
                    ),
                    line_count=len(accepted),
                    font_size=first.font_size,
                )
            )

        candidates.sort(
            key=lambda item: (
                item.bbox.y0,
                item.bbox.x0,
                item.label,
            )
        )

        return candidates

    def detect_document(
        self,
        document: pymupdf.Document,
    ) -> list[CaptionCandidate]:
        candidates = []

        for page_number, page in enumerate(
            document,
            start=1,
        ):
            candidates.extend(
                self.detect_page(
                    page,
                    page_number,
                )
            )

        return candidates
