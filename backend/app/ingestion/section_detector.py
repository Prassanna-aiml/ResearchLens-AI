import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

import pymupdf

NUMBER_PATTERN = re.compile(
    r"^\d{1,2}(?:\.\d{1,2}){0,5}\.?$"
)

NUMBERED_HEADING_PATTERN = re.compile(
    r"^(\d{1,2}(?:\.\d{1,2}){0,5})\.?\s+(.+)$"
)

KNOWN_HEADINGS = {
    "abstract",
    "introduction",
    "background",
    "related work",
    "literature review",
    "methodology",
    "methods",
    "materials and methods",
    "proposed method",
    "model architecture",
    "experimental setup",
    "experiments",
    "results",
    "results and discussion",
    "discussion",
    "limitations",
    "future work",
    "conclusion",
    "conclusions",
    "references",
    "bibliography",
    "appendix",
    "acknowledgments",
    "acknowledgements",
    "supplementary material",
}


@dataclass(frozen=True)
class LayoutLine:
    text: str
    font_size: float
    bold: bool
    bbox: tuple[float, float, float, float]


@dataclass(frozen=True)
class OutlineEntry:
    title: str
    level: int
    page_number: int


@dataclass(frozen=True)
class DetectedHeading:
    title: str
    number: str | None
    level: int
    page_number: int
    start_char: int
    end_char: int
    detection_method: str


def normalize_heading(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return " ".join(text.casefold().split())


def split_heading(text: str) -> tuple[str | None, str]:
    text = " ".join(text.split())

    match = NUMBERED_HEADING_PATTERN.fullmatch(text)

    if match:
        return match.group(1), match.group(2).strip()

    return None, text


class SectionDetector:
    def extract_lines(
        self,
        page: pymupdf.Page,
    ) -> list[LayoutLine]:

        lines = []

        layout = page.get_text(
            "dict",
            flags=pymupdf.TEXTFLAGS_DICT
            & ~pymupdf.TEXT_PRESERVE_IMAGES,
            sort=True,
        )

        for block in layout["blocks"]:

            if block["type"] != 0:
                continue

            for line in block.get("lines", []):

                direction = line.get("dir", (1.0, 0.0))

                if abs(direction[1]) > 0.1:
                    continue

                spans = [
                    span
                    for span in line.get("spans", [])
                    if span["text"].strip()
                ]

                if not spans:
                    continue

                text = "".join(
                    span["text"] for span in spans
                ).strip()

                if not text:
                    continue

                lines.append(
                    LayoutLine(
                        text=text,
                        font_size=max(
                            span["size"] for span in spans
                        ),
                        bold=all(
                            bool(span["flags"] & 16)
                            for span in spans
                        ),
                        bbox=tuple(line["bbox"]),
                    )
                )

        return sorted(
            lines,
            key=lambda line: (
                line.bbox[1],
                line.bbox[0],
            ),
        )

    @staticmethod
    def estimate_body_font(
        lines: list[LayoutLine],
    ) -> float:

        sizes = Counter()

        for line in lines:

            if len(line.text) < 30:
                continue

            if line.bold:
                continue

            size = round(line.font_size * 2) / 2

            sizes[size] += len(line.text)

        if not sizes:
            return 10.0

        return sizes.most_common(1)[0][0]

    @staticmethod
    def extract_outline(
        document: pymupdf.Document,
    ) -> list[OutlineEntry]:

        entries = []

        for level, title, page_number in document.get_toc():

            if not 1 <= page_number <= document.page_count:
                continue

            if not title.strip() or level < 1:
                continue

            _, clean_title = split_heading(title)

            entries.append(
                OutlineEntry(
                    title=clean_title,
                    level=level,
                    page_number=page_number,
                )
            )

        return entries

    @staticmethod
    def merge_numbered_lines(
        lines: list[LayoutLine],
    ) -> list[LayoutLine]:

        merged = []
        consumed = set()

        for index, line in enumerate(lines):

            if index in consumed:
                continue

            if not NUMBER_PATTERN.fullmatch(line.text):
                merged.append(line)
                continue

            if not line.bold:
                merged.append(line)
                continue

            match_index = None

            for other_index in range(
                index + 1,
                len(lines),
            ):

                if other_index in consumed:
                    continue

                other = lines[other_index]

                vertical_gap = (
                    other.bbox[1] - line.bbox[1]
                )

                if vertical_gap > 2.0:
                    break

                horizontal_gap = (
                    other.bbox[0] - line.bbox[2]
                )

                if not 0 <= horizontal_gap <= 40:
                    continue

                if not other.bold:
                    continue

                if abs(
                    line.font_size - other.font_size
                ) > 0.5:
                    continue

                if not any(
                    char.isalpha()
                    for char in other.text
                ):
                    continue

                match_index = other_index
                break

            if match_index is None:
                merged.append(line)
                continue

            other = lines[match_index]

            merged.append(
                LayoutLine(
                    text=f"{line.text} {other.text}",
                    font_size=max(
                        line.font_size,
                        other.font_size,
                    ),
                    bold=True,
                    bbox=(
                        min(line.bbox[0], other.bbox[0]),
                        min(line.bbox[1], other.bbox[1]),
                        max(line.bbox[2], other.bbox[2]),
                        max(line.bbox[3], other.bbox[3]),
                    ),
                )
            )

            consumed.add(match_index)

        return merged

    @staticmethod
    def is_plausible_title(title: str) -> bool:

        if not title:
            return False

        if len(title) > 120:
            return False

        if len(title.split()) > 18:
            return False

        if not any(char.isalpha() for char in title):
            return False

        if title.endswith((".", ":", ",", ";", "?")):
            return False

        return not re.match(
            r"^(figure|fig\.?|table|algorithm|equation)\s+\d",
            title,
            re.IGNORECASE,
        )

    @staticmethod
    def find_heading_spans(
        text: str,
        title: str,
        number: str | None,
    ) -> list[tuple[int, int]]:

        words = title.split()

        if not words:
            return []

        title_pattern = r"\s+".join(
            re.escape(word) for word in words
        )

        if number is not None:
            prefix = (
                re.escape(number)
                + r"\.?\s+"
            )
        else:
            prefix = ""

        pattern = re.compile(
            r"^[ \t]*"
            + prefix
            + title_pattern
            + r"[ \t]*$",
            re.IGNORECASE | re.MULTILINE,
        )

        return [
            (match.start(), match.end())
            for match in pattern.finditer(text)
        ]

    @staticmethod
    def find_inline_heading_spans(
        text: str,
        title: str,
    ) -> list[tuple[int, int]]:

        if normalize_heading(title) not in KNOWN_HEADINGS:
            return []

        title_pattern = r"[ \t]+".join(
            re.escape(word)
            for word in title.split()
        )

        pattern = re.compile(
            r"^[ \t]*"
            + title_pattern
            + r"(?:[ \t]*:?[ \t]{2,}|:[ \t]+)"
            + r"(?=\S)",
            re.IGNORECASE | re.MULTILINE,
        )

        return [
            (match.start(), match.end())
            for match in pattern.finditer(text)
        ]

    def detect_page(
        self,
        page_number: int,
        text: str,
        lines: list[LayoutLine],
        outline: list[OutlineEntry],
        body_font_size: float,
        document_title: str = "",
    ) -> list[DetectedHeading]:

        outline_lookup = {
            normalize_heading(entry.title): entry
            for entry in outline
            if entry.page_number == page_number
        }

        headings = []
        used_spans = set()

        for line in self.merge_numbered_lines(lines):

            number, title = split_heading(line.text)

            if not self.is_plausible_title(title):
                continue

            normalized = normalize_heading(title)

            if (
                document_title
                and normalized
                == normalize_heading(document_title)
            ):
                continue

            outline_entry = outline_lookup.get(normalized)

            larger_font = (
                line.font_size >= body_font_size + 0.75
            )

            if outline_entry is not None:
                level = outline_entry.level
                method = "outline"

            elif normalized in KNOWN_HEADINGS:

                if not line.bold and not larger_font:
                    continue

                level = (
                    len(number.split("."))
                    if number
                    else 1
                )

                method = "known_heading"

            elif number and line.bold:

                level = len(number.split("."))
                method = "numbered_heading"

            elif (
                line.bold
                and larger_font
                and page_number > 1
            ):

                level = 1
                method = "typography"

            else:
                continue

            spans = self.find_heading_spans(
                text=text,
                title=title,
                number=number,
            )

            if (
                not spans
                and number is None
                and method == "known_heading"
                and line.bold
            ):
                spans = self.find_inline_heading_spans(
                    text=text,
                    title=title,
                )

                if len(spans) == 1:
                    method = "inline_heading"

            # Ambiguous or unaligned matches are skipped
            # rather than creating incorrect boundaries.
            if len(spans) != 1:
                continue

            start_char, end_char = spans[0]

            if (start_char, end_char) in used_spans:
                continue

            used_spans.add((start_char, end_char))

            headings.append(
                DetectedHeading(
                    title=title,
                    number=number,
                    level=level,
                    page_number=page_number,
                    start_char=start_char,
                    end_char=end_char,
                    detection_method=method,
                )
            )

        return sorted(
            headings,
            key=lambda heading: heading.start_char,
        )
