import re
from urllib.parse import urlsplit


class ArxivIdentifierError(ValueError):
    """Raised when an arXiv identifier is invalid."""


class ArxivIdentifier:
    MODERN_PATTERN = re.compile(
        r"[0-9]{2}(?:0[1-9]|1[0-2])"
        r"\.[0-9]{4,5}"
        r"(?:v[1-9][0-9]*)?"
    )

    LEGACY_PATTERN = re.compile(
        r"[a-z][a-z0-9-]*(?:\.[A-Z]{2})?"
        r"/[0-9]{2}(?:0[1-9]|1[0-2])"
        r"[0-9]{3}"
        r"(?:v[1-9][0-9]*)?"
    )

    TRUSTED_HOSTS = frozenset({"arxiv.org", "export.arxiv.org"})

    @classmethod
    def normalize(cls, value: str) -> str:
        if not isinstance(value, str):
            raise ArxivIdentifierError("arXiv identifier must be a string.")

        identifier = value.strip()

        if not identifier or len(identifier) > 100:
            raise ArxivIdentifierError("Invalid arXiv identifier length.")

        if identifier.lower().startswith("arxiv:"):
            identifier = identifier[6:]

        if "://" in identifier:
            try:
                parsed = urlsplit(identifier)
            except ValueError as exc:
                raise ArxivIdentifierError("Invalid arXiv URL.") from exc

            if (
                parsed.scheme not in {"http", "https"}
                or parsed.netloc.lower() not in cls.TRUSTED_HOSTS
                or parsed.query
                or parsed.fragment
            ):
                raise ArxivIdentifierError("Untrusted arXiv URL.")

            if parsed.path.startswith("/abs/"):
                identifier = parsed.path[5:]

            elif parsed.path.startswith("/pdf/"):
                identifier = parsed.path[5:]

                identifier = identifier.removesuffix(".pdf")

            else:
                raise ArxivIdentifierError("Unsupported arXiv URL path.")

        if not (
            cls.MODERN_PATTERN.fullmatch(identifier)
            or cls.LEGACY_PATTERN.fullmatch(identifier)
        ):
            raise ArxivIdentifierError("Invalid arXiv identifier syntax.")

        return identifier

    @classmethod
    def abstract_url(cls, value: str) -> str:
        identifier = cls.normalize(value)

        return f"https://arxiv.org/abs/{identifier}"

    @classmethod
    def pdf_url(cls, value: str) -> str:
        identifier = cls.normalize(value)

        return f"https://arxiv.org/pdf/{identifier}"

    @classmethod
    def base_identifier(cls, value: str) -> str:
        identifier = cls.normalize(value)

        return re.sub(
            r"v[1-9][0-9]*$",
            "",
            identifier,
        )
