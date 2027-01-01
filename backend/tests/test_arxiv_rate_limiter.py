from concurrent.futures import ThreadPoolExecutor

import pytest

from app.discovery.rate_limiter import ArxivRateLimiter


class FakeClock:
    def __init__(self):
        self.now = 100.0
        self.sleeps = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def fake_clock():
    return FakeClock()


@pytest.fixture
def limiter(fake_clock):
    return ArxivRateLimiter(
        minimum_interval=3.0,
        clock=fake_clock.clock,
        sleeper=fake_clock.sleep,
    )


def test_first_request_immediate(
    limiter,
    fake_clock,
):
    assert limiter.wait() == 0.0
    assert fake_clock.sleeps == []


def test_second_request_waits(
    limiter,
    fake_clock,
):
    limiter.wait()

    assert limiter.wait() == 3.0
    assert fake_clock.sleeps == [3.0]


def test_partial_interval(
    limiter,
    fake_clock,
):
    limiter.wait()

    fake_clock.now += 1.0

    assert limiter.wait() == 2.0


def test_elapsed_interval(
    limiter,
    fake_clock,
):
    limiter.wait()

    fake_clock.now += 5.0

    assert limiter.wait() == 0.0


def test_multiple_requests(
    limiter,
    fake_clock,
):
    delays = [limiter.wait() for _ in range(5)]

    assert delays == [
        0.0,
        3.0,
        3.0,
        3.0,
        3.0,
    ]

    assert fake_clock.now == 112.0


def test_concurrent_requests(
    limiter,
    fake_clock,
):
    with ThreadPoolExecutor(max_workers=8) as executor:
        delays = list(
            executor.map(
                lambda _: limiter.wait(),
                range(20),
            )
        )

    assert delays.count(0.0) == 1
    assert delays.count(3.0) == 19
    assert fake_clock.now == 157.0


def test_zero_interval(fake_clock):
    limiter = ArxivRateLimiter(
        minimum_interval=0.0,
        clock=fake_clock.clock,
        sleeper=fake_clock.sleep,
    )

    assert limiter.wait() == 0.0
    assert limiter.wait() == 0.0


@pytest.mark.parametrize(
    "interval",
    [
        -1,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_interval(interval):
    with pytest.raises(ValueError):
        ArxivRateLimiter(minimum_interval=interval)
