"""Neutral verification of sustained Linux CPU-roof fitness evidence."""

from __future__ import annotations

import math
from itertools import pairwise
from pathlib import PurePosixPath
from typing import cast

from ..errors import ConfigurationError
from ..schemas import JsonObject, JsonValue
from .common import as_json_object, object_field, positive_uint64_field, unsigned_64_field
from .cpu_roof_probe_types import CpuRoofFitnessSample, VerifiedCpuRoofFitness

# contract: standalone sustained-quiet-v3 policy mirrored by native types.hpp; binding-tested.
PREFLIGHT_SAMPLE_COUNT = 4
PREFLIGHT_INTERVAL_NANOSECONDS = 10_000_000_000
MAXIMUM_CPU_BUSY_PERCENT = 5
PROC_STAT_CPU_COUNTER_COUNT = 8
_IDLE_INDEX = 3
_IOWAIT_INDEX = 4
MAXIMUM_CPU_TEMPERATURE_MILLICELSIUS = 80_000
MAXIMUM_CPU_TEMPERATURE_DRIFT_MILLICELSIUS = 5_000
MINIMUM_AVAILABLE_MEMORY_RATIO_NUMERATOR = 4
MINIMUM_AVAILABLE_MEMORY_RATIO_DENOMINATOR = 5


def verify_fitness(document: JsonObject) -> VerifiedCpuRoofFitness:
    """Recompute the complete sustained preflight, scope, and postflight verdict."""

    scope = object_field(document, "scope")
    scope_fields = _verify_scope(scope)
    _verify_thresholds(object_field(document, "thresholds"))
    preflight = object_field(document, "preflight")
    if preflight["verdict"] != "pass":
        raise ConfigurationError("CPU fitness preflight verdict must report pass")
    start = positive_uint64_field(
        preflight, "start_monotonic_nanoseconds", label_prefix="CPU fitness"
    )
    samples = tuple(
        _sample(as_json_object(value)) for value in cast(list[JsonValue], preflight["samples"])
    )
    _verify_preflight_samples(samples)
    postflight = object_field(document, "postflight")
    post_sample = _sample(object_field(postflight, "sample"))
    if post_sample.sample_index != PREFLIGHT_SAMPLE_COUNT:
        raise ConfigurationError("CPU fitness postflight sample index must follow preflight")
    if post_sample.elapsed_nanoseconds < samples[-1].elapsed_nanoseconds:
        raise ConfigurationError("CPU fitness postflight elapsed time precedes preflight")
    _require_stable_capacity((*samples, post_sample))
    drift = unsigned_64_field(
        postflight, "absolute_temperature_drift_millicelsius", label_prefix="CPU fitness"
    )
    expected_drift = abs(
        post_sample.cpu_temperature_millicelsius - samples[-1].cpu_temperature_millicelsius
    )
    if drift != expected_drift:
        raise ConfigurationError("CPU fitness temperature drift disagrees with retained samples")
    limits_passed = _postflight_passes(samples[0], post_sample, drift)
    if cast(bool, postflight["limits_passed"]) is not limits_passed:
        raise ConfigurationError("CPU fitness postflight verdict disagrees with retained samples")
    return VerifiedCpuRoofFitness(
        scope_fields,
        start,
        samples,
        post_sample,
        drift,
        limits_passed,
    )


def fitness_binding_fields(fitness: VerifiedCpuRoofFitness) -> tuple[str, ...]:
    """Serialize fitness evidence exactly as the native measurement binding does."""

    fields = [
        *fitness.scope_fields,
        str(PREFLIGHT_SAMPLE_COUNT),
        str(PREFLIGHT_INTERVAL_NANOSECONDS),
        str(MAXIMUM_CPU_BUSY_PERCENT),
        str(MAXIMUM_CPU_TEMPERATURE_MILLICELSIUS),
        str(MAXIMUM_CPU_TEMPERATURE_DRIFT_MILLICELSIUS),
        str(MINIMUM_AVAILABLE_MEMORY_RATIO_NUMERATOR),
        str(MINIMUM_AVAILABLE_MEMORY_RATIO_DENOMINATOR),
        "true",
        str(fitness.preflight_start_monotonic_nanoseconds),
    ]
    for sample in fitness.preflight_samples:
        fields.extend(_sample_binding_fields(sample))
    fields.extend(_sample_binding_fields(fitness.postflight_sample))
    fields.extend(
        (
            str(fitness.absolute_temperature_drift_millicelsius),
            "true" if fitness.postflight_limits_passed else "false",
        )
    )
    return tuple(fields)


def _verify_scope(document: JsonObject) -> tuple[str, ...]:
    temperature_text = cast(str, document["temperature_source_absolute_path"])
    temperature_path = PurePosixPath(temperature_text)
    if (
        not temperature_path.is_absolute()
        or ".." in temperature_path.parts
        or temperature_path.as_posix() != temperature_text
    ):
        raise ConfigurationError("CPU fitness temperature source must be canonical and absolute")
    if not temperature_path.is_relative_to("/sys/devices") or not (
        temperature_path.name == "temp"
        or (temperature_path.name.startswith("temp") and temperature_path.name.endswith("_input"))
    ):
        raise ConfigurationError(
            "CPU fitness temperature source must name a sysfs device attribute"
        )
    return (
        cast(str, document["cpu_usage_source"]),
        cast(str, document["cpu_usage_visibility"]),
        cast(str, document["load_source"]),
        cast(str, document["load_visibility"]),
        cast(str, document["memory_source"]),
        cast(str, document["swap_paging_source"]),
        cast(str, document["swap_paging_visibility"]),
        temperature_text,
        cast(str, document["process_visibility"]),
        cast(str, document["pid_namespace_identity"]),
        cast(str, document["publication_scope"]),
    )


def _verify_thresholds(document: JsonObject) -> None:
    expected: tuple[tuple[str, int | float | bool | str], ...] = (
        ("preflight_sample_count", PREFLIGHT_SAMPLE_COUNT),
        ("preflight_interval_nanoseconds", str(PREFLIGHT_INTERVAL_NANOSECONDS)),
        ("maximum_cpu_busy_percent", MAXIMUM_CPU_BUSY_PERCENT),
        ("maximum_cpu_temperature_millicelsius", str(MAXIMUM_CPU_TEMPERATURE_MILLICELSIUS)),
        (
            "maximum_cpu_temperature_drift_millicelsius",
            str(MAXIMUM_CPU_TEMPERATURE_DRIFT_MILLICELSIUS),
        ),
        (
            "minimum_available_memory_ratio_numerator",
            str(MINIMUM_AVAILABLE_MEMORY_RATIO_NUMERATOR),
        ),
        (
            "minimum_available_memory_ratio_denominator",
            str(MINIMUM_AVAILABLE_MEMORY_RATIO_DENOMINATOR),
        ),
        ("require_no_swap_paging", True),
    )
    if any(document[name] != value for name, value in expected):
        raise ConfigurationError("CPU fitness thresholds disagree with sustained-quiet policy")


def _cpu_busy_window_is_idle(earlier: CpuRoofFitnessSample, later: CpuRoofFitnessSample) -> bool:
    deltas = tuple(
        after - before
        for before, after in zip(earlier.cpu_stat_counters, later.cpu_stat_counters, strict=True)
    )
    if any(delta < 0 for delta in deltas):
        return False
    total = sum(deltas)
    if total <= 0:
        return False
    busy = total - deltas[_IDLE_INDEX] - deltas[_IOWAIT_INDEX]
    return busy * 100 <= MAXIMUM_CPU_BUSY_PERCENT * total


def _swap_paging_window_is_quiet(
    baseline: CpuRoofFitnessSample, later: CpuRoofFitnessSample
) -> bool:
    return (
        later.swap_pages_in == baseline.swap_pages_in
        and later.swap_pages_out == baseline.swap_pages_out
    )


def _verify_preflight_samples(samples: tuple[CpuRoofFitnessSample, ...]) -> None:
    if len(samples) != PREFLIGHT_SAMPLE_COUNT:
        raise ConfigurationError("CPU fitness requires four sustained preflight samples")
    if tuple(sample.sample_index for sample in samples) != tuple(range(PREFLIGHT_SAMPLE_COUNT)):
        raise ConfigurationError(
            "CPU fitness preflight sample indices must be complete and ordered"
        )
    baseline = samples[0]
    for earlier, later in pairwise(samples):
        if later.elapsed_nanoseconds - earlier.elapsed_nanoseconds < PREFLIGHT_INTERVAL_NANOSECONDS:
            raise ConfigurationError("CPU fitness samples do not span each ten-second interval")
        if not _cpu_busy_window_is_idle(earlier, later):
            raise ConfigurationError("CPU fitness preflight verdict hides an unfit sample")
        if not _swap_paging_window_is_quiet(baseline, later):
            raise ConfigurationError("CPU fitness preflight verdict hides an unfit sample")
    for sample in samples:
        if not _sample_passes_preflight(sample):
            raise ConfigurationError("CPU fitness preflight verdict hides an unfit sample")
    _require_stable_capacity(samples)


def _cpu_stat_counters(document: JsonObject) -> tuple[int, ...]:
    raw = cast(list[JsonValue], document["cpu_stat_counters"])
    if len(raw) != PROC_STAT_CPU_COUNTER_COUNT:
        raise ConfigurationError("CPU fitness /proc/stat sample must have eight counters")
    return tuple(
        unsigned_64_field({"counter": value}, "counter", label_prefix="CPU fitness")
        for value in raw
    )


def _sample(document: JsonObject) -> CpuRoofFitnessSample:
    load = float(cast(int | float, document["load_average_1m"]))
    if not math.isfinite(load) or load < 0:
        raise ConfigurationError("CPU fitness load sample must be finite and nonnegative")
    return CpuRoofFitnessSample(
        cast(int, document["sample_index"]),
        unsigned_64_field(document, "elapsed_nanoseconds", label_prefix="CPU fitness"),
        load,
        positive_uint64_field(document, "cpu_temperature_millicelsius", label_prefix="CPU fitness"),
        positive_uint64_field(document, "memory_total_kibibytes", label_prefix="CPU fitness"),
        positive_uint64_field(document, "memory_available_kibibytes", label_prefix="CPU fitness"),
        unsigned_64_field(document, "swap_total_kibibytes", label_prefix="CPU fitness"),
        unsigned_64_field(document, "swap_free_kibibytes", label_prefix="CPU fitness"),
        _cpu_stat_counters(document),
        unsigned_64_field(document, "swap_pages_in", label_prefix="CPU fitness"),
        unsigned_64_field(document, "swap_pages_out", label_prefix="CPU fitness"),
    )


def _sample_passes_preflight(sample: CpuRoofFitnessSample) -> bool:
    return (
        sample.cpu_temperature_millicelsius <= MAXIMUM_CPU_TEMPERATURE_MILLICELSIUS
        and _memory_passes(sample)
    )


def _postflight_passes(
    baseline: CpuRoofFitnessSample, sample: CpuRoofFitnessSample, drift: int
) -> bool:
    return (
        sample.cpu_temperature_millicelsius <= MAXIMUM_CPU_TEMPERATURE_MILLICELSIUS
        and drift <= MAXIMUM_CPU_TEMPERATURE_DRIFT_MILLICELSIUS
        and _memory_passes(sample)
        and _swap_paging_window_is_quiet(baseline, sample)
    )


def _memory_passes(sample: CpuRoofFitnessSample) -> bool:
    return (
        sample.memory_available_kibibytes <= sample.memory_total_kibibytes
        and sample.memory_available_kibibytes * MINIMUM_AVAILABLE_MEMORY_RATIO_DENOMINATOR
        >= sample.memory_total_kibibytes * MINIMUM_AVAILABLE_MEMORY_RATIO_NUMERATOR
    )


def _require_stable_capacity(samples: tuple[CpuRoofFitnessSample, ...]) -> None:
    capacities = {
        (sample.memory_total_kibibytes, sample.swap_total_kibibytes) for sample in samples
    }
    if len(capacities) != 1:
        raise ConfigurationError("CPU fitness memory or swap capacity changed during session")


def _sample_binding_fields(sample: CpuRoofFitnessSample) -> tuple[str, ...]:
    return (
        str(sample.sample_index),
        str(sample.elapsed_nanoseconds),
        format(sample.load_average_1m, ".17g"),
        str(sample.cpu_temperature_millicelsius),
        str(sample.memory_total_kibibytes),
        str(sample.memory_available_kibibytes),
        str(sample.swap_total_kibibytes),
        str(sample.swap_free_kibibytes),
        *(str(counter) for counter in sample.cpu_stat_counters),
        str(sample.swap_pages_in),
        str(sample.swap_pages_out),
    )


def _format_counter_delta(before: int, after: int) -> str:
    if after > before:
        return f"+{after - before}"
    if after < before:
        return f"-{before - after}"
    return "0"


def _format_swap_paging_failure(baseline: CpuRoofFitnessSample, later: CpuRoofFitnessSample) -> str:
    in_delta = _format_counter_delta(baseline.swap_pages_in, later.swap_pages_in)
    out_delta = _format_counter_delta(baseline.swap_pages_out, later.swap_pages_out)
    return f"swap_paging=pswpin={in_delta},pswpout={out_delta}"


def postflight_failure_reasons(fitness: VerifiedCpuRoofFitness) -> tuple[str, ...]:
    """List every failing CPU postflight condition with its observed value."""

    baseline = fitness.preflight_samples[0]
    sample = fitness.postflight_sample
    drift = fitness.absolute_temperature_drift_millicelsius
    reasons: list[str] = []
    if sample.cpu_temperature_millicelsius > MAXIMUM_CPU_TEMPERATURE_MILLICELSIUS:
        reasons.append(f"temperature={sample.cpu_temperature_millicelsius}mC")
    if drift > MAXIMUM_CPU_TEMPERATURE_DRIFT_MILLICELSIUS:
        reasons.append(f"drift={drift}mC")
    if not _memory_passes(sample):
        reasons.append(
            f"memory={sample.memory_available_kibibytes}/{sample.memory_total_kibibytes}KiB"
        )
    if not _swap_paging_window_is_quiet(baseline, sample):
        reasons.append(_format_swap_paging_failure(baseline, sample))
    return tuple(reasons)


def format_postflight_failure_message(fitness: VerifiedCpuRoofFitness, *, detail: str) -> str:
    """Format a CPU postflight refusal naming every failing condition and observed value."""

    reasons = postflight_failure_reasons(fitness)
    suffix = f" ({', '.join(reasons)})" if reasons else ""
    return f"CPU postflight fitness failed: {detail}{suffix}"


__all__ = [
    "fitness_binding_fields",
    "format_postflight_failure_message",
    "postflight_failure_reasons",
    "verify_fitness",
]
