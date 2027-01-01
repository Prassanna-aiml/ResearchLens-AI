from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import mean, median


@dataclass(frozen=True, slots=True)
class LatencyMetrics:
    sample_count: int
    mean_ms: float
    median_ms: float
    min_ms: float
    max_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float


@dataclass(frozen=True, slots=True)
class TokenMetrics:
    sample_count: int
    available_samples: int
    missing_samples: int
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    mean_input_tokens: float | None
    mean_output_tokens: float | None
    mean_total_tokens: float | None


class PerformanceMetrics:
    @staticmethod
    def validate_latencies(
        values: Sequence[float],
    ) -> list[float]:
        if not values:
            raise ValueError("Latency samples cannot be empty.")

        result = []

        for value in values:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value < 0
            ):
                raise ValueError("Latency must be finite and nonnegative.")

            result.append(float(value))

        return sorted(result)

    @classmethod
    def percentile(
        cls,
        values: Sequence[float],
        percentile: float,
    ) -> float:
        if (
            isinstance(percentile, bool)
            or not isinstance(percentile, (int, float))
            or not isfinite(percentile)
            or not 0 <= percentile <= 100
        ):
            raise ValueError("Percentile must be between 0 and 100.")

        ordered = cls.validate_latencies(values)

        position = (len(ordered) - 1) * percentile / 100

        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)

        fraction = position - lower

        return ordered[lower] + fraction * (ordered[upper] - ordered[lower])

    @classmethod
    def latency(
        cls,
        values: Sequence[float],
    ) -> LatencyMetrics:
        ordered = cls.validate_latencies(values)

        return LatencyMetrics(
            sample_count=len(ordered),
            mean_ms=mean(ordered),
            median_ms=median(ordered),
            min_ms=ordered[0],
            max_ms=ordered[-1],
            p90_ms=cls.percentile(ordered, 90),
            p95_ms=cls.percentile(ordered, 95),
            p99_ms=cls.percentile(ordered, 99),
        )

    @staticmethod
    def tokens(
        samples: Sequence[dict[str, int] | None],
    ) -> TokenMetrics:
        available = []

        for sample in samples:
            if sample is None:
                continue

            required = {
                "input_tokens",
                "output_tokens",
                "total_tokens",
            }

            if not required.issubset(sample):
                raise ValueError("Missing token usage fields.")

            for key in required:
                value = sample[key]

                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError("Token counts must be nonnegative integers.")

            available.append(sample)

        count = len(available)

        input_tokens = sum(row["input_tokens"] for row in available)

        output_tokens = sum(row["output_tokens"] for row in available)

        total_tokens = sum(row["total_tokens"] for row in available)

        return TokenMetrics(
            sample_count=len(samples),
            available_samples=count,
            missing_samples=len(samples) - count,
            total_input_tokens=input_tokens,
            total_output_tokens=output_tokens,
            total_tokens=total_tokens,
            mean_input_tokens=(input_tokens / count if count else None),
            mean_output_tokens=(output_tokens / count if count else None),
            mean_total_tokens=(total_tokens / count if count else None),
        )
