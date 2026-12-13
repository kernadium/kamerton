"""Deterministic descriptive statistics shared by reports, without execution."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal, localcontext

from .jsonio import BenchmarkError, JsonObject

_TWO = 2


def descriptive_statistics(values: list[int]) -> JsonObject:
    if not values or any(value <= 0 for value in values):
        raise BenchmarkError("BENCH_SAMPLE_DURATION", "statistics need positive samples")
    mean = Decimal(sum(values)) / Decimal(len(values))
    median_value = median(values)
    divergence = abs(mean - median_value) / median_value
    return {
        "arithmetic_mean_ns": decimal_text(mean),
        "count": len(values),
        "maximum_ns": max(values),
        "mean_median_divergence": decimal_text(divergence),
        "median_ns": decimal_text(median_value),
        "minimum_ns": min(values),
        "observed_range_ns": max(values) - min(values),
    }


def median_decimal(values: Sequence[Decimal]) -> Decimal:
    """Return the middle value for odd counts or the mean of the two middle values for even."""
    if not values:
        raise BenchmarkError("BENCH_SAMPLE_DURATION", "median requires at least one value")
    ordered = sorted(values)
    middle = len(ordered) // _TWO
    if len(ordered) % _TWO:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / Decimal(_TWO)


def median(values: Sequence[int]) -> Decimal:
    return median_decimal([Decimal(value) for value in values])


def decimal_text(value: Decimal) -> str:
    with localcontext() as context:
        context.prec = 34
        rendered = format(+value, "f")
        if "." in rendered:
            rendered = rendered.rstrip("0").rstrip(".")
    return rendered or "0"


def geometric_mean(values: list[Decimal]) -> Decimal:
    if not values or any(value <= 0 for value in values):
        raise BenchmarkError("BENCH_RATIO", "geometric mean requires positive ratios")
    with localcontext() as context:
        context.prec = 40
        return (sum(value.ln() for value in values) / Decimal(len(values))).exp()


def warmup_is_stable(durations_ns: list[int], stable_last: int, ratio_max: str) -> bool:
    if len(durations_ns) < stable_last:
        return False
    window = durations_ns[-stable_last:]
    if any(value <= 0 for value in window):
        raise BenchmarkError("BENCH_SAMPLE_DURATION", "sample durations must be positive")
    return Decimal(max(window)) / Decimal(min(window)) <= Decimal(ratio_max)
