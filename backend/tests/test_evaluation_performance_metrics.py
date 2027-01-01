import pytest

from app.evaluation.performance_metrics import PerformanceMetrics


def test_latency_summary():
    result = PerformanceMetrics.latency([500, 100, 300, 200, 400])

    assert result.sample_count == 5
    assert result.mean_ms == 300
    assert result.median_ms == 300
    assert result.min_ms == 100
    assert result.max_ms == 500
    assert result.p90_ms == pytest.approx(460)
    assert result.p95_ms == pytest.approx(480)
    assert result.p99_ms == pytest.approx(496)


def test_single_latency_sample():
    result = PerformanceMetrics.latency([125])

    assert result.mean_ms == 125
    assert result.p95_ms == 125
    assert result.p99_ms == 125


def test_zero_latency():
    result = PerformanceMetrics.latency([0, 0])

    assert result.mean_ms == 0
    assert result.p95_ms == 0


@pytest.mark.parametrize(
    "values",
    [
        [],
        [-1],
        [float("nan")],
        [float("inf")],
        [float("-inf")],
        [True],
        ["100"],
    ],
)
def test_invalid_latencies(values):
    with pytest.raises(ValueError):
        PerformanceMetrics.latency(values)


@pytest.mark.parametrize(
    "percentile",
    [
        -1,
        101,
        float("nan"),
        float("inf"),
        True,
        "95",
    ],
)
def test_invalid_percentiles(percentile):
    with pytest.raises(ValueError):
        PerformanceMetrics.percentile(
            [100, 200],
            percentile,
        )


@pytest.mark.parametrize(
    ("percentile", "expected"),
    [
        (0, 100),
        (25, 150),
        (50, 200),
        (75, 250),
        (100, 300),
    ],
)
def test_percentile_interpolation(
    percentile,
    expected,
):
    assert PerformanceMetrics.percentile(
        [300, 100, 200],
        percentile,
    ) == pytest.approx(expected)


def test_token_summary():
    result = PerformanceMetrics.tokens(
        [
            {
                "input_tokens": 100,
                "output_tokens": 20,
                "total_tokens": 120,
            },
            {
                "input_tokens": 200,
                "output_tokens": 40,
                "total_tokens": 240,
            },
        ]
    )

    assert result.sample_count == 2
    assert result.available_samples == 2
    assert result.missing_samples == 0
    assert result.total_input_tokens == 300
    assert result.total_output_tokens == 60
    assert result.total_tokens == 360
    assert result.mean_input_tokens == 150
    assert result.mean_output_tokens == 30
    assert result.mean_total_tokens == 180


def test_missing_token_usage():
    result = PerformanceMetrics.tokens(
        [
            None,
            {
                "input_tokens": 100,
                "output_tokens": 20,
                "total_tokens": 120,
            },
        ]
    )

    assert result.sample_count == 2
    assert result.available_samples == 1
    assert result.missing_samples == 1
    assert result.mean_total_tokens == 120


@pytest.mark.parametrize("samples", [[], [None, None]])
def test_unavailable_token_usage(samples):
    result = PerformanceMetrics.tokens(samples)

    assert result.available_samples == 0
    assert result.total_tokens == 0
    assert result.mean_input_tokens is None
    assert result.mean_output_tokens is None
    assert result.mean_total_tokens is None


def test_provider_reported_total_preserved():
    result = PerformanceMetrics.tokens(
        [
            {
                "input_tokens": 100,
                "output_tokens": 20,
                "total_tokens": 150,
            }
        ]
    )

    assert result.total_tokens == 150


def test_missing_token_fields():
    with pytest.raises(ValueError):
        PerformanceMetrics.tokens([{"input_tokens": 100}])


@pytest.mark.parametrize(
    "value",
    [-1, True, 1.5, "100", float("nan")],
)
def test_invalid_token_counts(value):
    with pytest.raises(ValueError):
        PerformanceMetrics.tokens(
            [
                {
                    "input_tokens": value,
                    "output_tokens": 20,
                    "total_tokens": 120,
                }
            ]
        )
