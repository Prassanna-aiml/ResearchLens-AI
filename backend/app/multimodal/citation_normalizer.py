import re

_GROUPED_CITATION_PATTERN = re.compile(
    r"\[([1-9][0-9]{0,17}"
    r"(?:[ \t]*,[ \t]*[1-9][0-9]{0,17})+)\]"
)


def normalize_citations(answer: str) -> str:
    """Convert grouped citations into canonical citations.

    Example:
        [1, 2, 6] becomes [1][2][6].

    Source identifiers are preserved. Unsupported citation
    formats remain unchanged for strict downstream validation.
    """

    def replace_group(match: re.Match[str]) -> str:
        source_ids = [
            source_id.strip()
            for source_id in match.group(1).split(",")
        ]

        return "".join(
            f"[{source_id}]"
            for source_id in source_ids
        )

    return _GROUPED_CITATION_PATTERN.sub(
        replace_group,
        answer,
    )
