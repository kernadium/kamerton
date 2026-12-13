"""Pure leaf time-budget constants, parameter validation, warm-up stopping, and slowdown helpers."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Self

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
)
from ..statistics import median_decimal, warmup_is_stable
from .duration_schedule import (
    MAXIMUM_LOAD_COMPILE_BUDGET_SECONDS,
    MAXIMUM_MIN_WARM_ROUNDS,
    MAXIMUM_STARTS_PER_POINT,
    StartIntervalSchedule,
    parse_start_schedule,
)
from .train_sequence_inputs import TRAIN_SESSION_BASIS, is_train_session

__all__ = [
    "DEFAULT_ANSWER_WAIT_LIMIT_SECONDS",
    "DEFAULT_FORWARD_SCORED_RUN_BUDGET_SECONDS",
    "DEFAULT_INTERVALS_PER_START",
    "DEFAULT_INTERVAL_COUNT",
    "DEFAULT_LOAD_COMPILE_BUDGET_SECONDS",
    "DEFAULT_MIN_WARM_ROUNDS",
    "DEFAULT_STARTS_PER_POINT",
    "DEFAULT_TARGET_DURATION_NS",
    "DEFAULT_TRAIN_SCORED_RUN_BUDGET_SECONDS",
    "DEFAULT_WARMUP_TIME_CAP_SECONDS",
    "LATER_START_CRASHED_REASON",
    "LATER_START_FAILURE_REASONS",
    "LATER_START_HUNG_REASON",
    "LATER_START_OOM_REASON",
    "MAXIMUM_ANSWER_WAIT_LIMIT_SECONDS",
    "MAXIMUM_POINT_BYTES",
    "MAXIMUM_POINT_FILES",
    "MAXIMUM_POINT_WALL_TIME_LIMIT_SECONDS",
    "MAXIMUM_SCORED_RUN_BUDGET_SECONDS",
    "MAXIMUM_STEP_SAFETY_LIMIT_SECONDS",
    "MAXIMUM_WARM_ROUNDS",
    "MAXIMUM_WARM_TIME_CAP_SECONDS",
    "POINT_WALL_TIME_LIMIT_REASON",
    "SAMPLING_FIELDS",
    "TIME_BUDGET_FIELDS",
    "TIME_BUDGET_POLICY",
    "TRAIN_MULTI_STEP_COMMAND_TIMEOUT_SECONDS",
    "TRAIN_SESSION_BASIS",
    "WARM_END_REPLAYED_CALIBRATION",
    "BaseTimeBudget",
    "collect_warmup_failure_reasons",
    "completed_ns",
    "compute_warm_slowdown",
    "did_not_finish_within_budget_text",
    "evaluate_warm_stop",
    "format_time_budget_label",
    "is_train_session",
    "parse_budget_ratio",
    "remaining_point_ms",
    "train_session_observations",
    "validate_session_sampling",
    "validate_time_budget_fields",
    "warmup_end_failure_reason",
]

TIME_BUDGET_POLICY = "session_time_budget"
POINT_WALL_TIME_LIMIT_REASON = "point_wall_time_limit_seconds"
LATER_START_CRASHED_REASON = "later_start_crashed"
LATER_START_HUNG_REASON = "later_start_hung"
LATER_START_OOM_REASON = "later_start_out_of_memory"
LATER_START_FAILURE_REASONS = frozenset(
    {
        LATER_START_CRASHED_REASON,
        LATER_START_HUNG_REASON,
        LATER_START_OOM_REASON,
    }
)
WARM_END_REPLAYED_CALIBRATION = "replayed_calibration_count"
MAXIMUM_POINT_FILES = 4096
MAXIMUM_POINT_BYTES = 128 << 20
DEFAULT_ANSWER_WAIT_LIMIT_SECONDS = 3600
MAXIMUM_ANSWER_WAIT_LIMIT_SECONDS = 86400
MAXIMUM_STEP_SAFETY_LIMIT_SECONDS = 3600
TRAIN_MULTI_STEP_COMMAND_TIMEOUT_SECONDS = 300
MAXIMUM_SCORED_RUN_BUDGET_SECONDS = 3600
MAXIMUM_POINT_WALL_TIME_LIMIT_SECONDS = 86400
MAXIMUM_WARM_TIME_CAP_SECONDS = 7200
MAXIMUM_WARM_ROUNDS = 4096

DEFAULT_STARTS_PER_POINT = 3
DEFAULT_INTERVALS_PER_START = 3
DEFAULT_INTERVAL_COUNT = DEFAULT_STARTS_PER_POINT * DEFAULT_INTERVALS_PER_START
DEFAULT_STABLE_LAST = 3
DEFAULT_STABLE_RATIO_MAX = "1.10"
DEFAULT_TARGET_DURATION_NS = 10_000_000_000
DEFAULT_FORWARD_SCORED_RUN_BUDGET_SECONDS = 600
DEFAULT_TRAIN_SCORED_RUN_BUDGET_SECONDS = 900
DEFAULT_LOAD_COMPILE_BUDGET_SECONDS = 600
DEFAULT_MIN_WARM_ROUNDS = 6
# Named per-start warm-up time ceiling so slow single-op routes cannot spend hours warming up.
DEFAULT_WARMUP_TIME_CAP_SECONDS = 600

_NANOSECONDS = 1_000_000_000
_SECONDS_PER_MINUTE = 60
_SECONDS_PER_HOUR = 3600
_LARGEST = (1 << 63) - 1
_MAXIMUM_STABLE_LAST = 16


def format_time_budget_label(seconds: int) -> str:
    """Format a positive budget in seconds as '1-hour', '15-minute', or 'N-second'."""
    if seconds % _SECONDS_PER_HOUR == 0:
        return f"{seconds // _SECONDS_PER_HOUR}-hour"
    if seconds % _SECONDS_PER_MINUTE == 0:
        return f"{seconds // _SECONDS_PER_MINUTE}-minute"
    return f"{seconds}-second"


def did_not_finish_within_budget_text(seconds: int) -> str:
    """Render the public plain-English message for a point stopped by its time budget."""
    return (
        f"not measured: did not finish within the {format_time_budget_label(seconds)} time budget"
    )


_WARMUP_BUDGET_LIMIT_ENDS = frozenset(
    {
        "scored_run_budget_seconds",
        POINT_WALL_TIME_LIMIT_REASON,
    }
)
_WARMUP_RESOURCE_LIMIT_ENDS = frozenset(
    {
        "retained_evidence",
        "work_allowance",
    }
)


def _record_measured_intervals(record: JsonObject) -> bool:
    """True when a session record produced measured intervals or completed calibration."""
    if record.get("measured_duration_ns") is not None:
        return True
    multi = record.get("measured_intervals_ns")
    if isinstance(multi, list) and len(multi) > 0:
        return True
    return record.get("stage") == "calibration" and record.get("calibrated_work_count") is not None


def warmup_end_failure_reason(
    warm_end: object,
    *,
    warm_stable: object = None,
    has_measured_intervals: bool = False,
) -> str | None:
    """Map one session warm_end/warm_stable pair to its report reason, or None when clean.

    If work_allowance or retained_evidence cut warm-up short and the start still went on to
    measure intervals (or complete calibration), warm-up did not settle (warmup_unsettled).
    If the start stopped before measuring, name the stopping resource limit instead.
    """
    if warm_end == "warm_time_cap":
        return "warmup_cut_by_time_cap"
    if isinstance(warm_end, str) and warm_end in _WARMUP_BUDGET_LIMIT_ENDS:
        return f"limit_{warm_end}"
    if isinstance(warm_end, str) and warm_end in _WARMUP_RESOURCE_LIMIT_ENDS:
        return "warmup_unsettled" if has_measured_intervals else f"limit_{warm_end}"
    if warm_end == "stable":
        return None
    if warm_end == WARM_END_REPLAYED_CALIBRATION:
        return None if warm_stable is True else "warmup_unsettled"
    return "warmup_unsettled"


def collect_warmup_failure_reasons(
    records: Sequence[JsonObject], *, require_fallback: bool = False
) -> list[str]:
    """Deduplicated warm-up failure or limit reasons across retained session records."""
    reasons: list[str] = []
    for record in records:
        reason = warmup_end_failure_reason(
            record.get("warm_end"),
            warm_stable=record.get("warm_stable"),
            has_measured_intervals=_record_measured_intervals(record),
        )
        if reason is not None and reason not in reasons:
            reasons.append(reason)
    return reasons or (["warmup_unsettled"] if require_fallback else [])


SAMPLING_FIELDS = frozenset(
    {
        "interval_count",
        "starts_per_point",
        "interval_schedule",
        "stable_last",
        "stable_ratio_max",
    }
)

TIME_BUDGET_FIELDS = frozenset(
    {
        "warm_round_target_ns",
        "warm_minimum_ns",
        "warm_maximum_ns",
        "min_warm_rounds",
        "warm_time_cap_seconds",
        "target_duration_ns",
        "scored_run_budget_seconds",
        "point_wall_time_limit_seconds",
        "load_compile_budget_seconds",
        "slowdown_ratio_max",
        "evidence_byte_limit",
        "evidence_file_limit",
        "change",
    }
)


def train_session_observations(metadata: JsonObject) -> list[JsonValue]:
    """Return retained calibration, optional FINISH reference, and scored session observations."""
    observations: list[JsonValue] = []
    if metadata.get("calibration") is not None:
        observations.append(metadata["calibration"])
    finish_ref = metadata.get("finish_reference")
    if finish_ref is not None:
        observations.append(require_object(finish_ref, "train session finish_reference"))
    if "intervals" not in metadata:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "train_session metadata missing intervals")
    observations.extend(require_array(metadata["intervals"], "train session intervals"))
    return observations


def parse_budget_ratio(value: object, label: str) -> Decimal:
    """Parse an explicit finite decimal ratio string for session time-budget settings."""
    if type(value) is not str:
        raise BenchmarkError("BENCH_SESSION_POLICY", f"{label} must be a decimal string")
    try:
        parsed = Decimal(value)
    except ArithmeticError as error:
        raise BenchmarkError("BENCH_SESSION_POLICY", f"invalid {label}") from error
    if not parsed.is_finite():
        raise BenchmarkError("BENCH_SESSION_POLICY", f"invalid {label}")
    return parsed


def validate_session_sampling(
    sampling: JsonObject, *, label: str, enforce_exact: bool = False
) -> StartIntervalSchedule:
    """Validate closed sampling settings shared by forward and training sessions."""
    require_exact_fields(sampling, SAMPLING_FIELDS, label)
    interval_count = require_integer(
        sampling["interval_count"], 1, MAXIMUM_STARTS_PER_POINT, f"{label} interval_count"
    )
    schedule = parse_start_schedule(sampling, interval_count)
    require_integer(sampling["stable_last"], 1, _MAXIMUM_STABLE_LAST, f"{label} stable_last")
    ratio = parse_budget_ratio(
        require_string(sampling["stable_ratio_max"], f"{label} stable_ratio_max"),
        f"{label} stable_ratio_max",
    )
    if ratio < 1:
        raise BenchmarkError("BENCH_SESSION_POLICY", f"{label} stable_ratio_max must be >= 1")
    expected_schedule = (DEFAULT_INTERVALS_PER_START,) * DEFAULT_STARTS_PER_POINT
    if enforce_exact and (
        schedule.interval_count != DEFAULT_INTERVAL_COUNT
        or schedule.starts_per_point != DEFAULT_STARTS_PER_POINT
        or schedule.interval_schedule != expected_schedule
        or sampling["stable_last"] != DEFAULT_STABLE_LAST
        or sampling["stable_ratio_max"] != DEFAULT_STABLE_RATIO_MAX
    ):
        raise BenchmarkError(
            "BENCH_SESSION_POLICY",
            f"{label} keeps 3 starts x 3 intervals (9 total), last-3 window and ratio 1.10",
        )
    return schedule


def validate_time_budget_fields(
    settings: JsonObject, *, label: str, extra_fields: frozenset[str] = frozenset()
) -> None:
    """Validate closed session_time_budget bounds shared by forward and training sessions."""
    require_exact_fields(settings, TIME_BUDGET_FIELDS | extra_fields, label)
    minimum = require_integer(settings["warm_minimum_ns"], 1, _LARGEST, "warm minimum")
    maximum = require_integer(settings["warm_maximum_ns"], minimum, _LARGEST, "warm maximum")
    require_integer(settings["warm_round_target_ns"], 1, maximum, "warm round target")
    require_integer(settings["min_warm_rounds"], 1, MAXIMUM_MIN_WARM_ROUNDS, "minimum warm rounds")
    warm_cap_s = require_integer(
        settings["warm_time_cap_seconds"],
        1,
        MAXIMUM_WARM_TIME_CAP_SECONDS,
        "warm time cap seconds",
    )
    if warm_cap_s * _NANOSECONDS < maximum:
        raise BenchmarkError(
            "BENCH_SESSION_POLICY", "warm_time_cap_seconds must be at least warm_maximum_ns"
        )
    require_integer(settings["target_duration_ns"], 1, _LARGEST, "target duration")
    scored_budget_s = require_integer(
        settings["scored_run_budget_seconds"],
        1,
        MAXIMUM_SCORED_RUN_BUDGET_SECONDS,
        "scored run budget seconds",
    )
    point_wall_s = require_integer(
        settings["point_wall_time_limit_seconds"],
        1,
        MAXIMUM_POINT_WALL_TIME_LIMIT_SECONDS,
        "point wall time limit seconds",
    )
    if point_wall_s < scored_budget_s:
        raise BenchmarkError(
            "BENCH_SESSION_POLICY",
            "point_wall_time_limit_seconds must be at least scored_run_budget_seconds",
        )
    require_integer(
        settings["load_compile_budget_seconds"],
        1,
        MAXIMUM_LOAD_COMPILE_BUDGET_SECONDS,
        "load compile budget seconds",
    )
    require_integer(settings["evidence_byte_limit"], 1, MAXIMUM_POINT_BYTES, "evidence bytes")
    require_integer(settings["evidence_file_limit"], 1, MAXIMUM_POINT_FILES, "evidence files")
    if parse_budget_ratio(settings["slowdown_ratio_max"], "slowdown ratio") < 1:
        raise BenchmarkError("BENCH_SESSION_POLICY", "slowdown ratio must be at least one")


@dataclass(frozen=True, slots=True)
class BaseTimeBudget:
    """Resolved shared time-budget settings in decision units."""

    round_target_ns: int
    warm_minimum_ns: int
    warm_maximum_ns: int
    min_warm_rounds: int
    warm_time_cap_seconds: int
    target_duration_ns: int
    scored_run_budget_seconds: int
    point_wall_time_limit_seconds: int
    load_compile_budget_seconds: int
    stable_last: int
    stable_ratio: str
    slowdown_ratio: Decimal
    interval_count: int
    starts_per_point: int
    interval_schedule: tuple[int, ...]

    @property
    def warm_time_cap_ns(self) -> int:
        return self.warm_time_cap_seconds * _NANOSECONDS

    @property
    def scored_run_budget_ns(self) -> int:
        return self.scored_run_budget_seconds * _NANOSECONDS

    @property
    def point_wall_time_limit_ns(self) -> int:
        return self.point_wall_time_limit_seconds * _NANOSECONDS

    @property
    def start_schedule(self) -> StartIntervalSchedule:
        return StartIntervalSchedule(
            starts_per_point=self.starts_per_point,
            interval_schedule=self.interval_schedule,
            interval_count=self.interval_count,
        )

    @property
    def is_multi_interval(self) -> bool:
        return any(count > 1 for count in self.interval_schedule)

    @classmethod
    def from_settings(cls, settings: JsonObject, sampling: JsonObject) -> Self:
        interval_count = int(str(sampling["interval_count"]))
        schedule = parse_start_schedule(sampling, interval_count)
        return cls(
            round_target_ns=int(str(settings["warm_round_target_ns"])),
            warm_minimum_ns=int(str(settings["warm_minimum_ns"])),
            warm_maximum_ns=int(str(settings["warm_maximum_ns"])),
            min_warm_rounds=int(str(settings["min_warm_rounds"])),
            warm_time_cap_seconds=int(str(settings["warm_time_cap_seconds"])),
            target_duration_ns=int(str(settings["target_duration_ns"])),
            scored_run_budget_seconds=int(str(settings["scored_run_budget_seconds"])),
            point_wall_time_limit_seconds=int(str(settings["point_wall_time_limit_seconds"])),
            load_compile_budget_seconds=int(str(settings["load_compile_budget_seconds"])),
            stable_last=int(str(sampling["stable_last"])),
            stable_ratio=str(sampling["stable_ratio_max"]),
            slowdown_ratio=parse_budget_ratio(settings["slowdown_ratio_max"], "slowdown ratio"),
            interval_count=interval_count,
            starts_per_point=schedule.starts_per_point,
            interval_schedule=schedule.interval_schedule,
        )


def evaluate_warm_stop(
    rounds_ns: list[int], warm_time_ns: int, budget: BaseTimeBudget
) -> str | None:
    """Stop warming on stability after warm_minimum_ns, on time cap, or at warm_maximum_ns.

    Stability is checked first so a window that settles when a cap arrives counts as stable.
    The warm_maximum_ns stop applies only after at least min_warm_rounds rounds, while
    warm_time_cap_ns prevents slow single-operation routes from spending hours warming up.
    """
    if warm_time_ns >= budget.warm_minimum_ns and warmup_is_stable(
        rounds_ns, budget.stable_last, budget.stable_ratio
    ):
        return "stable"
    if len(rounds_ns) >= MAXIMUM_WARM_ROUNDS:
        return "not_stable_at_maximum"
    if warm_time_ns >= budget.warm_time_cap_ns:
        return "warm_time_cap"
    if warm_time_ns >= budget.warm_maximum_ns and len(rounds_ns) >= budget.min_warm_rounds:
        return "not_stable_at_maximum"
    return None


def compute_warm_slowdown(
    rounds_ns: list[int],
    stable_last: int,
    slowdown_ratio: Decimal,
    *,
    format_median: Callable[[Decimal], str],
) -> JsonObject | None:
    """Flag when settled median exceeds slowdown_ratio times the fastest earlier round."""
    earlier = rounds_ns[:-stable_last]
    if len(rounds_ns) <= stable_last or not earlier:
        return None
    median = median_decimal([Decimal(value) for value in rounds_ns[-stable_last:]])
    fastest = min(earlier)
    ratio = median / Decimal(fastest)
    return {
        "settled_median_ns": format_median(median),
        "fastest_earlier_round_ns": fastest,
        "ratio": f"{ratio:.6f}",
        "flagged": ratio > slowdown_ratio,
    }


def completed_ns(record: JsonValue) -> int:
    """Read the retained monotonic completion timestamp of one session exchange."""
    wall = require_object(require_object(record, "exchange")["wall_observation"], "wall")
    return require_integer(wall["completed_ns"], 1, _LARGEST, "acknowledgement completion")


def remaining_point_ms(deadline_ns: int | None) -> int | None:
    """Return remaining milliseconds before a point deadline (ceiling), or raise once expired."""
    if deadline_ns is None:
        return None
    remaining_ns = deadline_ns - time.perf_counter_ns()
    if remaining_ns <= 0:
        raise BenchmarkError("BENCH_POINT_WALL_LIMIT", "point wall-time limit reached")
    return (remaining_ns + 999_999) // 1_000_000
