from collections.abc import Callable
from datetime import UTC
from email.utils import parsedate_to_datetime
from time import time


class RetryAfterError(ValueError):
    """Invalid HTTP Retry-After header."""


def parse_retry_after(
    value: str | None,
    wall_clock: Callable[[], float] = time,
) -> float | None:
    """Convert a Retry-After header into delay seconds."""

    if value is None:
        return None

    value = value.strip()

    if not value or len(value) > 128:
        raise RetryAfterError("Invalid Retry-After header.")

    if value.isascii() and value.isdecimal():
        if len(value) > 9:
            raise RetryAfterError("Retry-After delay is too large.")

        return float(int(value))

    try:
        retry_date = parsedate_to_datetime(value)

        if retry_date.tzinfo is None:
            raise ValueError("Missing timezone.")

        retry_timestamp = retry_date.astimezone(UTC).timestamp()

    except (TypeError, ValueError, OverflowError) as exc:
        raise RetryAfterError("Invalid Retry-After header.") from exc

    return max(
        0.0,
        retry_timestamp - wall_clock(),
    )
