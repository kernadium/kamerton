"""Shared time-budget sampling for forward sessions.

Warm-up stops on time and stability, and measured work is calibrated on warm steps. All routes
resolve the same committed settings into their plans. Results remain diagnostic: this sampling
policy does not itself establish numerical qualification, publication or a reference baseline.

Every decision here is a pure function of retained values (acknowledged durations, wall
observations and the plan), so replay recomputes each command and stop exactly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_integer,
    require_object,
)
from ..measurement.measurement_inference_inputs import MAXIMUM_SESSION_FORWARD_COUNT
from ..statistics import decimal_text, median, warmup_is_stable
from ..time_budget.time_budget_core import (
    MAXIMUM_POINT_BYTES,
    MAXIMUM_POINT_FILES,
    MAXIMUM_WARM_ROUNDS,
    TIME_BUDGET_POLICY,
    BaseTimeBudget,
    compute_warm_slowdown,
    evaluate_warm_stop,
    validate_session_sampling,
    validate_time_budget_fields,
)
from .parameters import is_session, is_single_start_slow_calibration, session_observations

__all__ = [
    "ALLOWANCE_MARGIN",
    "CALIBRATION_DOUBLING_PAIR_RUNS",
    "CORRECTNESS_TIMING_SCOPE",
    "MAXIMUM_POINT_BYTES",
    "MAXIMUM_POINT_FILES",
    "MAXIMUM_WARM_ROUNDS",
    "SESSION_FORWARD_SAFETY_BOUND",
    "TIME_BUDGET_MEMBER",
    "TIME_BUDGET_POLICY",
    "Exchange",
    "Phase",
    "SessionPlan",
    "Stage",
    "TimeBudget",
    "is_single_start_slow_forward",
    "is_time_budget",
    "ramp_round_work",
    "scored_allowance",
    "scored_forward_start_counts",
    "settling_round",
    "time_budget_settings",
    "time_budget_summary",
    "validate_time_budget",
    "warm_rounds",
    "warm_slowdown",
    "warm_stop",
]

TIME_BUDGET_MEMBER = "session_time_budget"
CORRECTNESS_TIMING_SCOPE = "correctness_ordinary_forward_session"
# The protocol's forward-session safety bound: an upper bound only;
# engines never allocate, pre-size or loop in proportion to it.
SESSION_FORWARD_SAFETY_BOUND = MAXIMUM_SESSION_FORWARD_COUNT
# Calibration heuristic: scored sessions may warm up to twice as fast as the
# fastest calibration round before the allowance binds. Not a guarantee or an admission gate.
ALLOWANCE_MARGIN = 2
# A doubling pair (W/2 and W) requires two calibration RUNs whenever W >= 2 (MEAS-001).
CALIBRATION_DOUBLING_PAIR_RUNS = 2
_PARAMETER_FIELDS = frozenset(
    {
        "measurement_basis",
        "sampling",
        "fitness",
        "lock_identity",
        "precision",
        "inference_cycle_length",
        "session_time_budget",
        "state_retention",
        "timeouts",
    }
)

type Stage = Literal["calibration", "score", "correctness"]
type Phase = Literal["ramp", "warm", "calibration", "measured", "correctness"]


def is_time_budget(parameters: JsonObject) -> bool:
    return is_session(parameters) and TIME_BUDGET_MEMBER in parameters


def time_budget_settings(parameters: JsonObject) -> JsonObject:
    return require_object(parameters[TIME_BUDGET_MEMBER], "forward session time budget")


def validate_time_budget(parameters: JsonObject) -> None:
    """Validate closed forward time-budget fields and interval sampling settings."""
    unknown = sorted(set(parameters) - _PARAMETER_FIELDS)
    if unknown:
        raise BenchmarkError(
            "BENCH_SESSION_POLICY",
            "unknown forward session parameter fields: " + ", ".join(unknown),
        )
    settings = time_budget_settings(parameters)
    sampling = require_object(parameters["sampling"], "interval sampling")
    validate_session_sampling(sampling, label="forward interval sampling", enforce_exact=True)
    validate_time_budget_fields(settings, label="forward session time budget")


@dataclass(frozen=True, slots=True)
class TimeBudget(BaseTimeBudget):
    """The plan's resolved settings in the units the decisions use."""

    @classmethod
    def from_parameters(cls, parameters: JsonObject) -> TimeBudget:
        validate_time_budget(parameters)
        return cls.from_settings(
            time_budget_settings(parameters),
            require_object(parameters["sampling"], "interval sampling"),
        )


def warm_stop(rounds_ns: list[int], warm_time_ns: int, budget: TimeBudget) -> str | None:
    """Stop warming on stability after warm_minimum_ns, at warm_time_cap, or after min rounds."""
    return evaluate_warm_stop(rounds_ns, warm_time_ns, budget)


def settling_round(rounds_ns: list[int], budget: TimeBudget) -> int | None:
    """Earliest round count after which every retained window stays within the ratio.

    An observed settling estimate within the retained warm-up, not proof of later stability.
    Without a stable final window there is no estimate.
    """
    window = budget.stable_last
    settled: int | None = None
    for end in range(len(rounds_ns), window - 1, -1):
        if not warmup_is_stable(rounds_ns[:end], window, budget.stable_ratio):
            break
        settled = end
    return settled


def warm_slowdown(rounds_ns: list[int], budget: TimeBudget) -> JsonObject | None:
    """Detect settled rounds slower than the fastest preceding round of the same size.

    Only rounds of the warm size compare; with no preceding round there is no comparison.
    """
    return compute_warm_slowdown(
        rounds_ns, budget.stable_last, budget.slowdown_ratio, format_median=str
    )


def scored_allowance(
    counts: tuple[int, int, int],
    fastest_round_ns: int,
    budget: TimeBudget,
    *,
    measured_intervals: int = 1,
) -> JsonObject:
    """Bounded scored-session allowance from calibration observations.

    The counts are W, N and K. Rounds stop on time or stability, so this binds only when every
    round runs much faster than calibration's fastest; that case stops warm-up with reason
    work_allowance. The allowance never falls below K or the minimum warm round count.
    """
    round_work, measured_work, cycle_length = counts
    max_warm_ns = max(budget.warm_maximum_ns, budget.warm_time_cap_ns)
    numerator = ALLOWANCE_MARGIN * max_warm_ns
    rounds = min(
        MAXIMUM_WARM_ROUNDS, max(budget.min_warm_rounds, -(-numerator // fastest_round_ns))
    )
    requested = round_work * rounds + measured_work * measured_intervals
    allowance = max(cycle_length, min(requested, SESSION_FORWARD_SAFETY_BOUND))
    return {
        "session_work_limit": allowance,
        "warm_round_limit": rounds,
        "clamped_to_safety_bound": requested > SESSION_FORWARD_SAFETY_BOUND,
    }


def scored_forward_start_counts(
    frozen: JsonObject, budget: TimeBudget, cycle_length: int, ordinal: int
) -> JsonObject:
    """Derive exact per-start scored counts from frozen calibration and declared schedule."""
    if ordinal < 0 or ordinal >= budget.starts_per_point:
        raise BenchmarkError(
            "BENCH_SESSION_REPLAY", "scored start ordinal exceeds declared start schedule"
        )
    base = require_object(frozen["counts"], "frozen counts")
    intervals_in_start = budget.interval_schedule[ordinal]
    round_work = int(str(base["warm_round_work_count"]))
    measured = int(str(base["measured_work_count"]))
    allowance = scored_allowance(
        (round_work, measured, cycle_length),
        int(str(frozen["fastest_round_ns"])),
        budget,
        measured_intervals=intervals_in_start,
    )
    return {
        **base,
        "session_work_limit": allowance["session_work_limit"],
        "measured_interval_count": intervals_in_start,
    }


@dataclass(frozen=True, slots=True)
class Exchange:
    """One acknowledged RUN, as retained: its phase, work and external duration."""

    phase: Phase
    work: int
    duration_ns: int


@dataclass(frozen=True, slots=True)
class SessionPlan:
    """The policy's next RUN for one session, from its own retained history only."""

    stage: Stage
    budget: TimeBudget
    round_work: int | None = None
    measured_work: int | None = None
    measured_intervals: int = 1

    def next_run(self, history: list[Exchange]) -> tuple[Phase, int] | None:
        """The next policy RUN, or None when the policy itself has finished this session."""
        if self.stage == "correctness":
            return None if history else ("correctness", 1)
        if self.stage == "score":
            return self._next_scored(history)
        return self._next_calibration(history)

    def _next_scored(self, history: list[Exchange]) -> tuple[Phase, int] | None:
        round_work = require_integer(self.round_work, 1, SESSION_FORWARD_SAFETY_BOUND, "W")
        measured = require_integer(self.measured_work, 1, SESSION_FORWARD_SAFETY_BOUND, "N")
        measured_done = sum(1 for exchange in history if exchange.phase == "measured")
        if measured_done >= self.measured_intervals:
            return None
        if measured_done > 0:
            return ("measured", measured)
        rounds = [exchange.duration_ns for exchange in history]
        if warm_stop(rounds, sum(rounds), self.budget) is not None:
            return ("measured", measured)
        return ("warm", round_work)

    def _next_calibration(self, history: list[Exchange]) -> tuple[Phase, int] | None:
        if not history:
            return ("ramp", 1)
        if is_single_start_slow_forward(history, self.budget):
            return ("measured", 1) if len(history) == 1 else None
        last = history[-1]
        if last.phase == "ramp" and last.duration_ns < self.budget.round_target_ns:
            return ("ramp", last.work * 2)
        if last.phase in ("ramp", "warm"):
            return self._after_warm_round(history, last.work)
        round_work = ramp_round_work(history, self.budget.round_target_ns)
        cal_count = sum(1 for item in history if item.phase == "calibration")
        if last.duration_ns >= self.budget.target_duration_ns and (
            round_work == 1 or cal_count >= CALIBRATION_DOUBLING_PAIR_RUNS
        ):
            return None
        return ("calibration", last.work * 2)

    def _after_warm_round(
        self, history: list[Exchange], round_work: int
    ) -> tuple[Phase, int] | None:
        warm_time = sum(exchange.duration_ns for exchange in history)
        rounds = warm_rounds(history, self.budget.round_target_ns)
        if warm_stop(rounds, warm_time, self.budget) is None:
            return ("warm", round_work)
        if round_work == 1 and rounds and rounds[-1] >= self.budget.target_duration_ns:
            return None
        return ("calibration", max(1, round_work // 2))


def is_single_start_slow_forward(history: Sequence[Exchange], budget: TimeBudget) -> bool:
    """True when one forward pass exceeds scored_run_budget_ns, switching to one start total.

    That single pass is the sole warm-up pass; one timed pass follows in the same start before
    FINISH, and no additional scored starts are launched.
    """
    return (
        bool(history)
        and history[0].phase == "ramp"
        and history[0].work == 1
        and history[0].duration_ns > budget.scored_run_budget_ns
    )


def ramp_round_work(history: list[Exchange], round_target_ns: int) -> int | None:
    """Work count W of the ramp RUN that reached the round target, or None before that."""
    reached = next(
        (item for item in history if item.phase == "ramp" and item.duration_ns >= round_target_ns),
        None,
    )
    return None if reached is None else reached.work


def warm_rounds(history: list[Exchange], round_target_ns: int) -> list[int]:
    """Durations of the equal warm rounds: the ramp RUN that reached the target, then warm RUNs.

    The ramp stops at its first RUN reaching the round target, so at most one ramp RUN is a
    round. Smaller ramp RUNs are not comparable and never enter the window or slowdown check.
    """
    return [
        exchange.duration_ns
        for exchange in history
        if exchange.phase == "warm"
        or (exchange.phase == "ramp" and exchange.duration_ns >= round_target_ns)
    ]


def _spread(values: list[int]) -> JsonObject | None:
    """Median and range of a session observation; absent when no session observed it."""
    if not values:
        return None
    ordered = sorted(values)
    return {
        "median_ns": decimal_text(median(ordered)),
        "minimum_ns": ordered[0],
        "maximum_ns": ordered[-1],
        "session_count": len(ordered),
    }


def time_budget_summary(metadata: JsonObject) -> JsonObject:
    """Time to full speed, unstable warm-ups and slowdown flags.

    Load time to READY is reported for every session method by the shared startup observations.
    """
    observations = session_observations(metadata)
    records = [
        require_object(
            require_object(require_object(value, "observation")["sample"], "sample")[
                "session_time_budget"
            ],
            "session record",
        )
        for value in observations
    ]
    scored = records[1:] if metadata["calibration"] is not None else records
    slowed: list[JsonValue] = [
        {"stage": record["stage"], "ordinal": index, "slowdown": record["warm_slowdown"]}
        for index, record in enumerate(records)
        if isinstance(record["warm_slowdown"], dict) and record["warm_slowdown"]["flagged"]
    ]
    return {
        "time_to_full_speed": _spread(
            [
                int(str(record["time_to_full_speed_ns"]))
                for record in scored
                if record["time_to_full_speed_ns"] is not None
            ]
        ),
        "warm_not_stable_sessions": sum(
            record["warm_end"] != "stable" and not is_single_start_slow_calibration(observation)
            for observation, record in zip(observations, records, strict=True)
        ),
        "warm_slowdown_sessions": slowed,
        "fix_list_flag": bool(slowed),
    }
