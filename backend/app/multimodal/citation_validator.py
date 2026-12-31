import re
from dataclasses import dataclass
from typing import Literal

CitationStatus = Literal[
    "answered",
    "insufficient_evidence",
    "invalid_citations",
]


@dataclass(frozen=True)
class CitationValidationResult:
    status: CitationStatus

    cited_source_ids: tuple[int, ...] = ()

    invalid_source_ids: tuple[int, ...] = ()

    reason: str = ""

    @property
    def is_valid(self) -> bool:
        return self.status == "answered"


class MultimodalCitationValidator:
    """Validate references to supplied multimodal evidence."""

    CITATION_PATTERN = re.compile(
        r"\[([0-9]+)\]"
    )

    NUMERIC_BRACKET_PATTERN = re.compile(
        r"\[\s*[+-]?[0-9][^\[\]]*\]"
    )

    ABSTENTION_TOKEN = "INSUFFICIENT_EVIDENCE"

    def validate(
        self,
        answer: str,
        available_source_ids: set[int],
    ) -> CitationValidationResult:

        for source_id in available_source_ids:
            if (
                isinstance(source_id, bool)
                or not isinstance(source_id, int)
                or source_id < 1
            ):
                raise ValueError(
                    "Available source IDs must be "
                    "positive integers."
                )

        normalized = answer.strip()

        if normalized == self.ABSTENTION_TOKEN:
            return CitationValidationResult(
                status="insufficient_evidence",
                reason="Model reported insufficient evidence.",
            )

        if not normalized:
            return CitationValidationResult(
                status="invalid_citations",
                reason="Generated answer is empty.",
            )

        if self.ABSTENTION_TOKEN in normalized:
            return CitationValidationResult(
                status="invalid_citations",
                reason="Mixed abstention and answer content.",
            )

        for match in self.NUMERIC_BRACKET_PATTERN.finditer(
            normalized
        ):
            if not self.CITATION_PATTERN.fullmatch(
                match.group()
            ):
                return CitationValidationResult(
                    status="invalid_citations",
                    reason="Unsupported citation format.",
                )

        cited_ids = set()

        for match in self.CITATION_PATTERN.finditer(
            normalized
        ):
            raw_id = match.group(1)

            if len(raw_id) > 18:
                return CitationValidationResult(
                    status="invalid_citations",
                    reason="Citation identifier is too long.",
                )

            source_id = int(raw_id)

            if str(source_id) != raw_id:
                return CitationValidationResult(
                    status="invalid_citations",
                    reason="Noncanonical citation identifier.",
                )

            cited_ids.add(source_id)

        if not cited_ids:
            return CitationValidationResult(
                status="invalid_citations",
                reason="Answer contains no source citations.",
            )

        invalid_ids = (
            cited_ids - available_source_ids
        )

        if invalid_ids:
            return CitationValidationResult(
                status="invalid_citations",
                cited_source_ids=tuple(sorted(cited_ids)),
                invalid_source_ids=tuple(sorted(invalid_ids)),
                reason="Answer cites unavailable evidence.",
            )

        return CitationValidationResult(
            status="answered",
            cited_source_ids=tuple(sorted(cited_ids)),
            reason="All cited source IDs are available.",
        )
