"""Exact native binary64 rate/median reproduction and adjacent rejection controls."""

import math
import statistics
from typing import cast

import pytest
from kamerton_benchmark.hardware_limits.errors import ConfigurationError
from kamerton_benchmark.hardware_limits.probe_reports.sample_series import verify_raw_samples
from kamerton_benchmark.hardware_limits.schemas import JsonObject, JsonValue


def _series(work: int) -> JsonObject:
    durations = tuple(9_000_000_000_000_001 + index for index in range(8))
    rates = [float(work) * 1_000_000_000.0 / float(duration) for duration in durations]
    return {
        "warmup_iterations": 1,
        "iterations_per_sample": 1,
        "sample_durations_nanoseconds": [str(value) for value in durations],
        "samples_per_second": cast(list[JsonValue], rates),
        "median_per_second": statistics.median(rates),
    }


@pytest.mark.parametrize(
    "work",
    [
        pytest.param(1, id="smallest-work"),
        pytest.param((1 << 53) + 1, id="binary64-integer-rounding-boundary"),
        pytest.param((1 << 64) - 1, id="uint64-maximum"),
    ],
)
def test_should_reproduce_native_rounding_exactly_when_checked_work_is_converted(work: int) -> None:
    # Given: exact uint64 work and durations, including values outside exact binary64 integers.
    document = _series(work)
    # When: the neutral verifier follows the producer's conversion/multiply/divide sequence.
    verified = verify_raw_samples(document, work, "fixture")
    # Then: the 17-digit round-trip values reproduce without an arbitrary tolerance.
    assert verified.rates_per_second == tuple(cast(list[float], document["samples_per_second"]))
    assert verified.median_per_second == document["median_per_second"]


@pytest.mark.parametrize(
    "field,value",
    [
        pytest.param("sample", "ulp", id="one-ulp-rate-change"),
        pytest.param("median", "ulp", id="one-ulp-median-change"),
        pytest.param("sample", "nan", id="nonfinite-rate"),
        pytest.param("median", "zero", id="nonpositive-median"),
    ],
)
def test_should_reject_changed_rates_when_raw_timings_do_not_reproduce(
    field: str, value: str
) -> None:
    # Given: one independently changed raw-sample summary, not a changed clock measurement.
    document = _series((1 << 53) + 1)
    rates = cast(list[float], document["samples_per_second"])
    original = rates[0] if field == "sample" else cast(float, document["median_per_second"])
    changed = (
        math.nextafter(original, math.inf)
        if value == "ulp"
        else (math.nan if value == "nan" else 0.0)
    )
    if field == "sample":
        rates[0] = changed
    else:
        document["median_per_second"] = changed
    # When: the actual rate and median rejection branches check the retained durations.
    with pytest.raises(
        ConfigurationError, match=r"reproduced raw timing|finite and positive"
    ) as failure:
        verify_raw_samples(document, (1 << 53) + 1, "fixture")
    # Then: even a single-ULP edit is rejected, not admitted by a loose relative threshold.
    assert str(failure.value).startswith(
        "fixture sample rate" if field == "sample" else "fixture median"
    )
