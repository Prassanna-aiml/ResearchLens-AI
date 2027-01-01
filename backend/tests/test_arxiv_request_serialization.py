from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import sleep

import pytest

from app.discovery.rate_limiter import ArxivRateLimiter


class FakeClock:
    def __init__(self):
        self.now = 0.0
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


def test_first_request_does_not_wait(limiter):
    with limiter.request_slot() as delay:
        assert delay == 0.0


def test_minimum_interval_after_request(
    limiter,
    fake_clock,
):
    with limiter.request_slot():
        fake_clock.now += 5.0

    with limiter.request_slot() as delay:
        assert delay == 3.0
        assert fake_clock.now == 8.0


def test_shared_cooldown(limiter, fake_clock):
    with limiter.request_slot():
        limiter.defer(10.0)

    with limiter.request_slot() as delay:
        assert delay == 10.0
        assert fake_clock.now == 10.0


def test_shorter_cooldown_does_not_override_longer(
    limiter,
):
    limiter.defer(15.0)
    limiter.defer(5.0)

    with limiter.request_slot() as delay:
        assert delay == 15.0


def test_minimum_interval_overrides_short_cooldown(
    limiter,
):
    with limiter.request_slot():
        limiter.defer(1.0)

    with limiter.request_slot() as delay:
        assert delay == 3.0


def test_cooldown_expires(limiter, fake_clock):
    limiter.defer(10.0)

    fake_clock.now = 11.0

    with limiter.request_slot() as delay:
        assert delay == 0.0


def test_exception_releases_lock(limiter):
    with pytest.raises(RuntimeError), limiter.request_slot():
        raise RuntimeError("Simulated HTTP failure")

    with limiter.request_slot() as delay:
        assert delay == 3.0


def test_cooldown_preserved_after_exception(limiter):
    with pytest.raises(RuntimeError), limiter.request_slot():
        limiter.defer(20.0)
        raise RuntimeError("Simulated rate limit")

    with limiter.request_slot() as delay:
        assert delay == 20.0


@pytest.mark.parametrize(
    "delay",
    [
        -1.0,
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
def test_invalid_cooldown_rejected(limiter, delay):
    with pytest.raises(ValueError):
        limiter.defer(delay)


def test_zero_cooldown_is_allowed(limiter):
    limiter.defer(0.0)

    with limiter.request_slot() as delay:
        assert delay == 0.0


def test_legacy_wait_respects_shared_cooldown(limiter):
    limiter.defer(12.0)

    assert limiter.wait() == 12.0


def test_request_slot_respects_legacy_wait(limiter):
    assert limiter.wait() == 0.0

    with limiter.request_slot() as delay:
        assert delay == 3.0


def test_concurrent_requests_do_not_overlap():
    limiter = ArxivRateLimiter(minimum_interval=0.0)

    first_entered = Event()
    release_first = Event()
    second_attempting = Event()
    second_entered = Event()

    def first_request():
        with limiter.request_slot():
            first_entered.set()

            assert release_first.wait(timeout=5)

    def second_request():
        second_attempting.set()

        with limiter.request_slot():
            second_entered.set()

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(first_request)

        try:
            assert first_entered.wait(timeout=5)

            second = executor.submit(second_request)

            assert second_attempting.wait(timeout=5)

            assert not second_entered.wait(timeout=0.1)

        finally:
            release_first.set()

        first.result(timeout=5)
        second.result(timeout=5)

    assert second_entered.is_set()


def test_multiple_workers_execute_exclusively():
    limiter = ArxivRateLimiter(minimum_interval=0.0)

    active = 0
    peak_active = 0
    completed = []

    def worker(index):
        nonlocal active, peak_active

        with limiter.request_slot():
            active += 1
            peak_active = max(peak_active, active)

            sleep(0.005)

            completed.append(index)
            active -= 1

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(worker, range(20)))

    assert peak_active == 1
    assert active == 0
    assert sorted(completed) == list(range(20))


def test_cooldown_exceeding_budget_is_rejected(
    limiter,
    fake_clock,
):
    from app.discovery.rate_limiter import ArxivCooldownError

    limiter.defer(120.0)

    with pytest.raises(ArxivCooldownError), limiter.request_slot(max_wait=30.0):
        pytest.fail("Request must not execute.")

    assert fake_clock.now == 0.0
    assert fake_clock.sleeps == []


def test_rejected_request_preserves_cooldown(
    limiter,
    fake_clock,
):
    from app.discovery.rate_limiter import ArxivCooldownError

    limiter.defer(120.0)

    with pytest.raises(ArxivCooldownError), limiter.request_slot(max_wait=30.0):
        pytest.fail("Request must not execute.")

    fake_clock.now = 100.0

    with limiter.request_slot(max_wait=30.0) as delay:
        assert delay == 20.0


def test_cooldown_equal_to_budget_is_allowed(limiter):
    limiter.defer(30.0)

    with limiter.request_slot(max_wait=30.0) as delay:
        assert delay == 30.0


def test_zero_budget_allows_immediate_request(limiter):
    with limiter.request_slot(max_wait=0.0) as delay:
        assert delay == 0.0


@pytest.mark.parametrize(
    "budget",
    [
        -1.0,
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
def test_invalid_waiting_budget(limiter, budget):
    with pytest.raises(ValueError), limiter.request_slot(max_wait=budget):
        pytest.fail("Invalid budget must be rejected.")


def test_rejected_request_does_not_extend_cooldown(
    limiter,
    fake_clock,
):
    from app.discovery.rate_limiter import ArxivCooldownError

    limiter.defer(1.0)

    with pytest.raises(ArxivCooldownError), limiter.request_slot(max_wait=0.0):
        pytest.fail("Request must not execute.")

    with limiter.request_slot(max_wait=1.0) as delay:
        assert delay == 1.0

    assert fake_clock.now == 1.0
