from datetime import UTC, datetime

import pytest

from app.discovery.retry_after import (
    RetryAfterError,
    parse_retry_after,
)


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (None, None),
        ("0", 0.0),
        ("1", 1.0),
        ("10", 10.0),
        ("120", 120.0),
        (" 30 ", 30.0),
        ("0005", 5.0),
        ("999999999", 999999999.0),
    ],
)
def test_numeric_retry_after(header, expected):
    assert parse_retry_after(header) == expected


@pytest.mark.parametrize(
    "header",
    [
        "",
        " ",
        "-1",
        "+5",
        "1.5",
        "NaN",
        "Infinity",
        "invalid",
        "9999999999",
        "9" * 129,
        "١٢",
        "01 Jan 2027 12:00:00",
    ],
)
def test_invalid_retry_after(header):
    with pytest.raises(RetryAfterError):
        parse_retry_after(header)


def test_future_http_date():
    now = datetime(
        2027,
        1,
        1,
        12,
        0,
        0,
        tzinfo=UTC,
    ).timestamp()

    delay = parse_retry_after(
        "Fri, 01 Jan 2027 12:00:10 GMT",
        wall_clock=lambda: now,
    )

    assert delay == 10.0


def test_past_http_date():
    now = datetime(
        2027,
        1,
        1,
        12,
        0,
        20,
        tzinfo=UTC,
    ).timestamp()

    delay = parse_retry_after(
        "Fri, 01 Jan 2027 12:00:10 GMT",
        wall_clock=lambda: now,
    )

    assert delay == 0.0


def test_current_http_date():
    now = datetime(
        2027,
        1,
        1,
        12,
        0,
        10,
        tzinfo=UTC,
    ).timestamp()

    delay = parse_retry_after(
        "Fri, 01 Jan 2027 12:00:10 GMT",
        wall_clock=lambda: now,
    )

    assert delay == 0.0


def test_http_date_with_timezone_offset():
    now = datetime(
        2027,
        1,
        1,
        12,
        0,
        0,
        tzinfo=UTC,
    ).timestamp()

    delay = parse_retry_after(
        "Fri, 01 Jan 2027 17:30:15 +0530",
        wall_clock=lambda: now,
    )

    assert delay == 15.0
