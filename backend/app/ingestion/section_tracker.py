from dataclasses import dataclass

from app.ingestion.section_classifier import (
    SectionClassifier,
    SectionType,
)
from app.ingestion.section_detector import (
    DetectedHeading,
)


@dataclass(frozen=True)
class SectionContext:
    title: str
    number: str | None
    level: int
    section_type: SectionType
    path: tuple[str, ...]
    start_page: int
    detection_method: str


@dataclass(frozen=True)
class SectionSegment:
    page_number: int
    start_char: int
    end_char: int
    text: str
    section: SectionContext | None


class SectionTracker:

    def __init__(
        self,
        classifier: SectionClassifier | None = None,
    ):

        self.classifier = (
            classifier
            if classifier is not None
            else SectionClassifier()
        )

        self._stack: list[SectionContext] = []
        self._last_page = 0

    @property
    def current_section(
        self,
    ) -> SectionContext | None:

        if not self._stack:
            return None

        return self._stack[-1]

    @property
    def section_path(self) -> tuple[str, ...]:

        return tuple(
            section.title
            for section in self._stack
        )

    def reset(self) -> None:

        self._stack.clear()
        self._last_page = 0

    def push_heading(
        self,
        heading: DetectedHeading,
    ) -> SectionContext:

        if heading.level < 1:
            raise ValueError(
                "Heading level must be positive."
            )

        if heading.page_number < 1:
            raise ValueError(
                "Page number must be positive."
            )

        if not heading.title.strip():
            raise ValueError(
                "Heading title cannot be empty."
            )

        while (
            self._stack
            and self._stack[-1].level
            >= heading.level
        ):
            self._stack.pop()

        parent = self.current_section

        section_type = self.classifier.classify(
            title=heading.title,
            parent_type=(
                parent.section_type
                if parent is not None
                else None
            ),
        )

        context = SectionContext(
            title=heading.title,
            number=heading.number,
            level=heading.level,
            section_type=section_type,
            path=(
                *self.section_path,
                heading.title,
            ),
            start_page=heading.page_number,
            detection_method=(
                heading.detection_method
            ),
        )

        self._stack.append(context)

        return context

    def segment_page(
        self,
        page_number: int,
        text: str,
        headings: list[DetectedHeading],
    ) -> list[SectionSegment]:

        if page_number <= self._last_page:
            raise ValueError(
                "Pages must be processed "
                "in increasing order."
            )

        ordered_headings = sorted(
            headings,
            key=lambda heading: heading.start_char,
        )

        previous_end = 0

        # Validate all headings before modifying state.
        for heading in ordered_headings:

            if heading.page_number != page_number:
                raise ValueError(
                    "Heading belongs to another page."
                )

            if not (
                0 <= heading.start_char
                < heading.end_char
                <= len(text)
            ):
                raise ValueError(
                    "Invalid heading offsets."
                )

            if heading.start_char < previous_end:
                raise ValueError(
                    "Overlapping heading boundaries."
                )

            if heading.level < 1:
                raise ValueError(
                    "Invalid heading level."
                )

            if not heading.title.strip():
                raise ValueError(
                    "Empty heading title."
                )

            previous_end = heading.end_char

        segments = []
        cursor = 0

        for heading in ordered_headings:

            if heading.start_char > cursor:

                segments.append(
                    SectionSegment(
                        page_number=page_number,
                        start_char=cursor,
                        end_char=heading.start_char,
                        text=text[
                            cursor:heading.start_char
                        ],
                        section=self.current_section,
                    )
                )

            self.push_heading(heading)

            cursor = heading.start_char

        if cursor < len(text):

            segments.append(
                SectionSegment(
                    page_number=page_number,
                    start_char=cursor,
                    end_char=len(text),
                    text=text[cursor:],
                    section=self.current_section,
                )
            )

        self._last_page = page_number

        return segments
