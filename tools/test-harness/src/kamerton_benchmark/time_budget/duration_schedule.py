"""Multi-interval start schedules, per-start summaries, and budget-stop metadata.

Schedules map fresh process starts to consecutive measured intervals (for example 3 fresh starts
delivering 3 intervals each for 9 total intervals), weighting each start equally and retaining
every interval. Budget-stop metadata keeps time and evidence limits distinct from engine errors.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import cast

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_integer,
    require_object,
)
from ..statistics import decimal_text, median_decimal

MAXIMUM_LOAD_COMPILE_BUDGET_SECONDS = 86400
MAXIMUM_MIN_WARM_ROUNDS = 16
MAXIMUM_STARTS_PER_POINT = 64


@dataclass(frozen=True, slots=True)
class StartIntervalSchedule:
    """Predeclared mapping from fresh process starts to consecutive measured intervals."""

    starts_per_point: int
    interval_schedule: tuple[int, ...]
    interval_count: int

    @property
    def is_multi_interval(self) -> bool:
        return any(count > 1 for count in self.interval_schedule)


def balanced_interval_schedule(interval_count: int, starts_per_point: int) -> tuple[int, ...]:
    """Split interval_count deterministically across starts_per_point (e.g. 9 over 3 -> 3/3/3)."""
    if starts_per_point < 1 or starts_per_point > interval_count:
        raise BenchmarkError(
            "BENCH_SESSION_POLICY",
            "starts_per_point must be between 1 and interval_count",
        )
    base, remainder = divmod(interval_count, starts_per_point)
    return tuple(base + (1 if index < remainder else 0) for index in range(starts_per_point))


def parse_start_schedule(sampling: JsonObject, interval_count: int) -> StartIntervalSchedule:
    """Require explicit starts_per_point and interval_schedule summing to interval_count."""
    if "starts_per_point" not in sampling or "interval_schedule" not in sampling:
        raise BenchmarkError(
            "BENCH_SESSION_POLICY",
            "sampling must declare starts_per_point and interval_schedule",
        )
    starts = require_integer(
        sampling["starts_per_point"], 1, MAXIMUM_STARTS_PER_POINT, "starts_per_point"
    )
    raw_schedule = require_array(sampling["interval_schedule"], "interval_schedule")
    if not raw_schedule or len(raw_schedule) > MAXIMUM_STARTS_PER_POINT:
        raise BenchmarkError(
            "BENCH_SESSION_POLICY",
            "interval_schedule must contain between 1 and 64 positive integers",
        )
    schedule = tuple(
        require_integer(item, 1, MAXIMUM_STARTS_PER_POINT, "interval_schedule entry")
        for item in raw_schedule
    )
    if sum(schedule) != interval_count:
        raise BenchmarkError(
            "BENCH_SESSION_POLICY",
            "interval_schedule must sum to interval_count",
        )
    if starts != len(schedule):
        raise BenchmarkError(
            "BENCH_SESSION_POLICY",
            "starts_per_point must equal len(interval_schedule)",
        )
    return StartIntervalSchedule(
        starts_per_point=starts,
        interval_schedule=schedule,
        interval_count=interval_count,
    )


def _range_over_median(values: Sequence[Decimal], median: Decimal) -> str | None:
    if not values or median <= 0:
        return None
    return decimal_text((max(values) - min(values)) / median)


@dataclass(frozen=True, slots=True)
class StartObservation:
    """Per-start measured durations, estimates, launch-to-READY time, and warm-up provenance."""

    start_ordinal: int
    measured_work_count: int | None
    interval_durations_ns: tuple[int, ...]
    interval_estimates_ns: tuple[Decimal, ...]
    load_to_ready_ns: int | None
    warm_rounds_ns: tuple[int, ...]
    warm_end: str | None
    warm_stable: bool | None


def _start_entry(schedule: StartIntervalSchedule, observation: StartObservation) -> JsonObject:
    estimates = observation.interval_estimates_ns
    planned = (
        schedule.interval_schedule[observation.start_ordinal]
        if observation.start_ordinal < len(schedule.interval_schedule)
        else len(estimates)
    )
    median = median_decimal(estimates) if estimates else None
    return {
        "start_ordinal": observation.start_ordinal,
        "planned_intervals": planned,
        "completed_intervals": len(estimates),
        "measured_work_count": observation.measured_work_count,
        "interval_durations_ns": cast(list[JsonValue], list(observation.interval_durations_ns)),
        "interval_estimates_ns": [decimal_text(value) for value in estimates],
        "median_ns": None if median is None else decimal_text(median),
        "minimum_ns": None if not estimates else decimal_text(min(estimates)),
        "maximum_ns": None if not estimates else decimal_text(max(estimates)),
        "range_over_median": (None if median is None else _range_over_median(estimates, median)),
        "load_to_ready_ns": observation.load_to_ready_ns,
        "warm_rounds_ns": cast(list[JsonValue], list(observation.warm_rounds_ns)),
        "warm_end": observation.warm_end,
        "warm_stable": observation.warm_stable,
    }


def summarize_start_intervals(
    schedule: StartIntervalSchedule,
    starts: Sequence[StartObservation],
) -> JsonObject:
    """Compute equal-start-weighted point median, per-start medians/spreads, and retain all."""
    per_start: list[JsonValue] = []
    start_medians: list[Decimal] = []
    all_estimates: list[Decimal] = []
    for observation in starts:
        per_start.append(_start_entry(schedule, observation))
        if observation.interval_estimates_ns:
            all_estimates.extend(observation.interval_estimates_ns)
            start_medians.append(median_decimal(observation.interval_estimates_ns))
    equal_weighted = median_decimal(start_medians) if start_medians else None
    unweighted = median_decimal(all_estimates) if all_estimates else None
    between_spread = (
        _range_over_median(start_medians, equal_weighted)
        if equal_weighted is not None and start_medians
        else None
    )
    return {
        "weighting": "equal_start_weight",
        "planned_starts": schedule.starts_per_point,
        "planned_interval_schedule": list(schedule.interval_schedule),
        "planned_intervals": schedule.interval_count,
        "completed_starts": len(start_medians),
        "completed_intervals": len(all_estimates),
        "all_intervals_retained": True,
        "equal_start_weighted_median_ns": (
            None if equal_weighted is None else decimal_text(equal_weighted)
        ),
        "all_interval_median_ns": None if unweighted is None else decimal_text(unweighted),
        "between_start_range_over_median": between_spread,
        "starts": per_start,
    }


@dataclass(frozen=True, slots=True)
class CensoredProgress:
    """Completed counts when a time or evidence limit stops a point early."""

    completed_starts: int
    planned_starts: int
    completed_intervals: int
    planned_intervals: int
    completed_work_units: int


@dataclass(frozen=True, slots=True)
class DurationReportSpec:
    """Schedule and stopping-limit flags controlling report summary fields."""

    schedule: StartIntervalSchedule
    limit_reason: str | None


def build_censored_outcome(
    limit_reason: str | None,
    progress: CensoredProgress,
) -> JsonObject | None:
    """Build explicit budget-stop metadata that never mislabels failures as slow estimates."""
    if limit_reason is None and progress.completed_intervals >= progress.planned_intervals:
        return None
    label = "partial_estimate" if progress.completed_intervals > 0 else "stopped_within_plan_limits"
    return {
        "label": label,
        "is_engine_error": False,
        "completed_starts": progress.completed_starts,
        "planned_starts": progress.planned_starts,
        "completed_intervals": progress.completed_intervals,
        "planned_intervals": progress.planned_intervals,
        "completed_work_units": progress.completed_work_units,
        "stop_reason": limit_reason,
    }


def measured_interval_record_fields(durations_ns: Sequence[int]) -> JsonObject:
    """Emit measured interval list and count on every scored session record."""
    return {
        "measured_intervals_ns": cast(list[JsonValue], list(durations_ns)),
        "measured_interval_count": len(durations_ns),
    }


def session_interval_durations_ns(record: JsonObject) -> list[int]:
    """Return all measured interval durations (ns) recorded in one start's session record."""
    multi = record.get("measured_intervals_ns")
    single = record.get("measured_duration_ns")
    if isinstance(multi, list):
        durations = [
            require_integer(item, 1, (1 << 63) - 1, "measured interval duration") for item in multi
        ]
        if durations:
            if "measured_duration_ns" in record and single != durations[0]:
                raise BenchmarkError(
                    "BENCH_SESSION_REPLAY",
                    "measured_duration_ns differs from first measured_intervals_ns entry",
                )
        elif single is not None:
            raise BenchmarkError(
                "BENCH_SESSION_REPLAY",
                "measured_duration_ns must be null when measured_intervals_ns is empty",
            )
        return durations
    if single is not None:
        return [require_integer(single, 1, (1 << 63) - 1, "measured duration")]
    return []


def _extract_start_observation(
    ordinal: int,
    item: JsonValue,
    estimates: Sequence[Decimal],
) -> StartObservation:
    sample = require_object(require_object(item, "interval")["sample"], "sample")
    record = require_object(sample["session_time_budget"], "session record")
    durations = tuple(session_interval_durations_ns(record))
    raw_work = record.get("measured_work_count")
    work_count = int(str(raw_work)) if type(raw_work) is int else None
    raw_load = sample.get("load_to_ready")
    load_ns: int | None = None
    if isinstance(raw_load, dict) and type(raw_load.get("duration_ns")) is int:
        load_ns = int(str(raw_load["duration_ns"]))
    elif type(record.get("load_to_ready_ns")) is int:
        load_ns = int(str(record["load_to_ready_ns"]))
    raw_warm = record.get("warm_rounds_ns")
    warm_rounds = (
        tuple(int(str(value)) for value in raw_warm if type(value) is int)
        if isinstance(raw_warm, list)
        else ()
    )
    raw_warm_end = record.get("warm_end")
    warm_end = str(raw_warm_end) if isinstance(raw_warm_end, str) else None
    raw_warm_stable = record.get("warm_stable")
    warm_stable = raw_warm_stable if type(raw_warm_stable) is bool else (warm_end == "stable")
    return StartObservation(
        start_ordinal=ordinal,
        measured_work_count=work_count,
        interval_durations_ns=durations,
        interval_estimates_ns=tuple(estimates),
        load_to_ready_ns=load_ns,
        warm_rounds_ns=warm_rounds,
        warm_end=warm_end,
        warm_stable=warm_stable,
    )


def collect_session_duration_extensions(
    spec: DurationReportSpec,
    intervals: Sequence[JsonValue],
    start_estimates: Sequence[Sequence[Decimal]],
) -> JsonObject:
    """Derive per-start schedule summary and optional partial/budget-stop metadata."""
    observations = [
        _extract_start_observation(ordinal, item, estimates)
        for ordinal, (item, estimates) in enumerate(zip(intervals, start_estimates, strict=True))
    ]
    completed_work = sum(
        int(
            str(
                require_object(
                    require_object(require_object(item, "interval")["sample"], "sample")[
                        "session_time_budget"
                    ],
                    "session record",
                )["completed_total_work"]
            )
        )
        for item in intervals
    )
    fields: JsonObject = {
        "start_schedule_summary": summarize_start_intervals(spec.schedule, observations)
    }
    progress = CensoredProgress(
        completed_starts=sum(1 for group in start_estimates if group),
        planned_starts=spec.schedule.starts_per_point,
        completed_intervals=sum(len(group) for group in start_estimates),
        planned_intervals=spec.schedule.interval_count,
        completed_work_units=completed_work,
    )
    censored = build_censored_outcome(spec.limit_reason, progress)
    if censored is not None:
        fields["censored_outcome"] = censored
    return fields


def apply_equal_start_median(speed: JsonObject, extensions: JsonObject) -> JsonObject:
    """Use equal-start-weighted median when a schedule observed at least one interval."""
    if speed.get("status") != "observed" or "start_schedule_summary" not in extensions:
        return speed
    weighted = require_object(extensions["start_schedule_summary"], "schedule")[
        "equal_start_weighted_median_ns"
    ]
    return speed if weighted is None else {**speed, "median_ns": weighted}


__all__ = [
    "MAXIMUM_LOAD_COMPILE_BUDGET_SECONDS",
    "MAXIMUM_MIN_WARM_ROUNDS",
    "MAXIMUM_STARTS_PER_POINT",
    "CensoredProgress",
    "DurationReportSpec",
    "StartIntervalSchedule",
    "StartObservation",
    "apply_equal_start_median",
    "balanced_interval_schedule",
    "build_censored_outcome",
    "collect_session_duration_extensions",
    "measured_interval_record_fields",
    "parse_start_schedule",
    "session_interval_durations_ns",
    "summarize_start_intervals",
]
