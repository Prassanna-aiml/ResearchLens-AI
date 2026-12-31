import re
from dataclasses import dataclass

from app.models.visual import VisualType


@dataclass(frozen=True)
class VisualReference:
    visual_type: VisualType
    identifier: str

    @property
    def label(self) -> str:
        return (
            f"{self.visual_type.value.title()} "
            f"{self.identifier}"
        )


_IDENTIFIER = r"[0-9]+[a-z]?(?:\.[0-9]+[a-z]?)*"

_REFERENCE_PATTERN = re.compile(
    rf"\b(?P<kind>figures?|figs?\.?|tables?)"
    rf"\s+(?P<identifiers>{_IDENTIFIER}"
    rf"(?:\s*(?:,\s*(?:and\s+)?|and\s+|&\s*)"
    rf"{_IDENTIFIER})*)\b",
    re.IGNORECASE,
)

_IDENTIFIER_PATTERN = re.compile(
    _IDENTIFIER,
    re.IGNORECASE,
)


def parse_visual_references(
    query: str,
) -> tuple[VisualReference, ...]:
    """Extract explicitly named figures and tables."""

    references: list[VisualReference] = []
    seen: set[VisualReference] = set()

    for match in _REFERENCE_PATTERN.finditer(query):
        kind = match.group("kind").lower()

        visual_type = (
            VisualType.TABLE
            if kind.startswith("table")
            else VisualType.FIGURE
        )

        for identifier in _IDENTIFIER_PATTERN.findall(
            match.group("identifiers")
        ):
            reference = VisualReference(
                visual_type=visual_type,
                identifier=identifier.lower(),
            )

            if reference not in seen:
                seen.add(reference)
                references.append(reference)

    return tuple(references)
