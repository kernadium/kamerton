"""One neutral synchronized-series recomputation for both native producers."""

import math
import statistics
from typing import cast

from ..errors import ConfigurationError
from ..schemas import JsonObject, JsonValue
from ..work_model.model_types import extent
from .roof_probe_types import VerifiedRawRoofSamples
from .roofline import MAXIMUM_ROOF_SAMPLE_COUNT, MINIMUM_ROOF_SAMPLE_COUNT

# derived: SI seconds-to-nanoseconds conversion, identical to the native producer.
_NANOSECONDS_PER_SECOND = 1_000_000_000.0


def verify_raw_samples(
    document: JsonObject, work_per_iteration: int, label: str
) -> VerifiedRawRoofSamples:
    warmup = cast(int, document["warmup_iterations"])
    iterations = cast(int, document["iterations_per_sample"])
    if extent(warmup) == 0 or extent(iterations) == 0:
        raise ConfigurationError("native sample policies must be positive exact integers")
    durations = tuple(
        int(cast(int | str, value))
        for value in cast(list[JsonValue], document["sample_durations_nanoseconds"])
    )
    rates = tuple(float(value) for value in cast(list[int | float], document["samples_per_second"]))
    if (
        len(durations) != len(rates)
        or not MINIMUM_ROOF_SAMPLE_COUNT <= len(durations) <= MAXIMUM_ROOF_SAMPLE_COUNT
        or any(extent(duration) == 0 for duration in durations)
    ):
        raise ConfigurationError(f"{label} duration and rate sample counts/extents disagree")
    total_work = extent(work_per_iteration, iterations)
    # Native converts the checked uint64 product, multiplies, then divides in binary64.
    # Positive normal rates cannot approach overflow, so std::midpoint uses (a+b)/2.
    computed = tuple(
        float(total_work) * _NANOSECONDS_PER_SECOND / float(duration) for duration in durations
    )
    for reported, reproduced in zip(rates, computed, strict=True):
        _require_exact_rate(reported, reproduced, f"{label} sample rate")
    median = float(statistics.median(computed))
    _require_exact_rate(
        float(cast(int | float, document["median_per_second"])), median, f"{label} median"
    )
    return VerifiedRawRoofSamples(
        warmup, iterations, work_per_iteration, durations, computed, median
    )


def _require_exact_rate(observed: float, expected: float, label: str) -> None:
    if not math.isfinite(observed) or observed <= 0.0:
        raise ConfigurationError(f"{label} must be finite and positive")
    if observed != expected:
        raise ConfigurationError(f"{label} disagrees with independently reproduced raw timing")
