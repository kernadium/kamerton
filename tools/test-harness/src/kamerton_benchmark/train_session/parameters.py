"""Shared parameters and closed bounds for ordinary_train_session_completed_work_v1."""

from __future__ import annotations

from dataclasses import dataclass

from ..jsonio import BenchmarkError, JsonObject, require_integer, require_object
from ..time_budget.time_budget_core import (
    DEFAULT_ANSWER_WAIT_LIMIT_SECONDS,
    MAXIMUM_ANSWER_WAIT_LIMIT_SECONDS,
    MAXIMUM_POINT_BYTES,
    MAXIMUM_POINT_FILES,
    MAXIMUM_SCORED_RUN_BUDGET_SECONDS,
    MAXIMUM_STEP_SAFETY_LIMIT_SECONDS,
    MAXIMUM_WARM_ROUNDS,
    TIME_BUDGET_POLICY,
    TRAIN_SESSION_BASIS,
    BaseTimeBudget,
    did_not_finish_within_budget_text,
    is_train_session,
    train_session_observations,
    validate_session_sampling,
    validate_time_budget_fields,
)
from ..time_budget.train_sequence_inputs import (
    MAXIMUM_CYCLIC_TRAIN_PAIRS,
    MAXIMUM_SESSION_TRAIN_STEPS,
)

TRAIN_SESSION_POLICY = TIME_BUDGET_POLICY
TRAIN_CORRECTNESS_TIMING_SCOPE = "correctness_ordinary_train_session"
TRAIN_SPEED_SCOPE = "warmed_ordinary_session_completed_work_diagnostic"
TRAIN_ESTIMATOR = "external_elapsed_ns_divided_by_acknowledged_completed_steps"
TRAIN_SESSION_SAFETY_BOUND = MAXIMUM_SESSION_TRAIN_STEPS
TRAIN_STATE_RETENTION = "records_only_diagnostic_v1"
PRECISION_RATIO_MAX = "0.10"
STEP_SAFETY_LIMIT_REASON = "stopped at the step safety limit"

__all__ = [
    "DEFAULT_ANSWER_WAIT_LIMIT_SECONDS",
    "MAXIMUM_ANSWER_WAIT_LIMIT_SECONDS",
    "MAXIMUM_POINT_BYTES",
    "MAXIMUM_POINT_FILES",
    "MAXIMUM_SCORED_RUN_BUDGET_SECONDS",
    "MAXIMUM_STEP_SAFETY_LIMIT_SECONDS",
    "MAXIMUM_WARM_ROUNDS",
    "PRECISION_RATIO_MAX",
    "STEP_SAFETY_LIMIT_REASON",
    "TRAIN_CORRECTNESS_TIMING_SCOPE",
    "TRAIN_ESTIMATOR",
    "TRAIN_SESSION_BASIS",
    "TRAIN_SESSION_POLICY",
    "TRAIN_SESSION_SAFETY_BOUND",
    "TRAIN_SPEED_SCOPE",
    "TRAIN_STATE_RETENTION",
    "TrainTimeBudget",
    "did_not_finish_within_budget_text",
    "is_train_session",
    "scored_start_counts",
    "scored_work_limit",
    "train_session_observations",
    "train_time_budget_settings",
    "validate_train_session_parameters",
]

_EXPECTED_PRECISION: JsonObject = {
    "metric": "observed_range_over_median",
    "maximum_ratio": PRECISION_RATIO_MAX,
    "positive_estimates_required": True,
}

TRAIN_TIME_BUDGET_EXTRA_FIELDS = frozenset(
    {
        "answer_wait_limit_seconds",
        "step_safety_limit_seconds",
        "train_input_byte_limit",
        "train_input_file_limit",
    }
)

_TRAIN_SESSION_PARAMETER_FIELDS = frozenset(
    {
        "measurement_basis",
        "sampling",
        "fitness",
        "lock_identity",
        "precision",
        "train_cycle_length",
        "session_time_budget",
        "state_retention",
        "timeouts",
    }
)


def _parse_step_safety_limit(settings: JsonObject) -> int:
    return require_integer(
        settings["step_safety_limit_seconds"],
        1,
        MAXIMUM_STEP_SAFETY_LIMIT_SECONDS,
        "step safety limit",
    )


def _parse_answer_wait_limit(settings: JsonObject) -> int:
    return require_integer(
        settings["answer_wait_limit_seconds"],
        1,
        MAXIMUM_ANSWER_WAIT_LIMIT_SECONDS,
        "answer wait limit",
    )


def _validate_train_budget_extras(settings: JsonObject) -> None:
    evidence_bytes = int(str(settings["evidence_byte_limit"]))
    evidence_files = int(str(settings["evidence_file_limit"]))
    require_integer(settings["train_input_byte_limit"], 1, evidence_bytes, "train input bytes")
    require_integer(settings["train_input_file_limit"], 2, evidence_files, "train input files")
    _parse_step_safety_limit(settings)
    _parse_answer_wait_limit(settings)


def train_time_budget_settings(parameters: JsonObject) -> JsonObject:
    """Return the validated session_time_budget object from measurement_parameters."""
    return require_object(parameters["session_time_budget"], "train session time budget")


def _validate_budget_change(change: object) -> None:
    if change is None:
        return
    if not isinstance(change, dict):
        raise BenchmarkError("BENCH_SESSION_POLICY", "session time budget change must be an object")
    declared = change.get("declared_settings")
    if declared is None:
        return
    if not isinstance(declared, dict) or not declared:
        raise BenchmarkError(
            "BENCH_SESSION_POLICY", "session time budget change declared_settings is invalid"
        )
    allowed = {"scored_run_budget_seconds", "answer_wait_limit_seconds"}
    if not set(declared).issubset(allowed):
        raise BenchmarkError(
            "BENCH_SESSION_POLICY", "session time budget change declared_settings is invalid"
        )
    if "scored_run_budget_seconds" in declared:
        require_integer(
            declared["scored_run_budget_seconds"],
            1,
            MAXIMUM_SCORED_RUN_BUDGET_SECONDS,
            "declared scored run budget seconds",
        )
    if "answer_wait_limit_seconds" in declared:
        require_integer(
            declared["answer_wait_limit_seconds"],
            1,
            MAXIMUM_ANSWER_WAIT_LIMIT_SECONDS,
            "declared answer wait limit",
        )


def validate_train_session_parameters(parameters: JsonObject) -> None:
    """Validate closed ordinary_train_session_completed_work_v1 measurement_parameters."""
    if not is_train_session(parameters):
        raise BenchmarkError("BENCH_SESSION_POLICY", "parameters do not select train session")
    if set(parameters) - _TRAIN_SESSION_PARAMETER_FIELDS:
        raise BenchmarkError(
            "BENCH_SESSION_POLICY", "train session parameters contain an unsupported field"
        )
    if (
        "state_retention" in parameters
        and parameters.get("state_retention") != TRAIN_STATE_RETENTION
    ):
        raise BenchmarkError(
            "BENCH_SESSION_POLICY", "train session requires records_only_diagnostic_v1"
        )
    require_integer(
        parameters.get("train_cycle_length"),
        1,
        MAXIMUM_CYCLIC_TRAIN_PAIRS,
        "train cycle length",
    )
    sampling = require_object(parameters["sampling"], "train session sampling")
    validate_session_sampling(sampling, label="train session sampling")
    precision = require_object(parameters.get("precision"), "train session precision")
    if precision != _EXPECTED_PRECISION:
        raise BenchmarkError(
            "BENCH_SESSION_POLICY",
            "train session precision requires observed_range_over_median <= 0.10",
        )
    settings = train_time_budget_settings(parameters)
    validate_time_budget_fields(
        settings,
        label="train session time budget",
        extra_fields=TRAIN_TIME_BUDGET_EXTRA_FIELDS,
    )
    _validate_train_budget_extras(settings)
    _validate_budget_change(settings["change"])


@dataclass(frozen=True, slots=True)
class TrainTimeBudget(BaseTimeBudget):
    """Resolved time-budget settings for ordinary training sessions."""

    cycle_length: int
    train_input_byte_limit: int
    train_input_file_limit: int
    step_safety_limit_seconds: int
    answer_wait_limit_seconds: int

    @classmethod
    def from_parameters(cls, parameters: JsonObject) -> TrainTimeBudget:
        validate_train_session_parameters(parameters)
        settings = train_time_budget_settings(parameters)
        base = BaseTimeBudget.from_settings(
            settings,
            require_object(parameters["sampling"], "train session sampling"),
        )
        return cls(
            round_target_ns=base.round_target_ns,
            warm_minimum_ns=base.warm_minimum_ns,
            warm_maximum_ns=base.warm_maximum_ns,
            min_warm_rounds=base.min_warm_rounds,
            warm_time_cap_seconds=base.warm_time_cap_seconds,
            target_duration_ns=base.target_duration_ns,
            scored_run_budget_seconds=base.scored_run_budget_seconds,
            point_wall_time_limit_seconds=base.point_wall_time_limit_seconds,
            load_compile_budget_seconds=base.load_compile_budget_seconds,
            stable_last=base.stable_last,
            stable_ratio=base.stable_ratio,
            slowdown_ratio=base.slowdown_ratio,
            interval_count=base.interval_count,
            starts_per_point=base.starts_per_point,
            interval_schedule=base.interval_schedule,
            cycle_length=int(str(parameters["train_cycle_length"])),
            train_input_byte_limit=int(str(settings["train_input_byte_limit"])),
            train_input_file_limit=int(str(settings["train_input_file_limit"])),
            step_safety_limit_seconds=_parse_step_safety_limit(settings),
            answer_wait_limit_seconds=_parse_answer_wait_limit(settings),
        )


def scored_work_limit(
    round_work: int,
    warm_round_count: int,
    measured_work: int,
    cycle_length: int,
    *,
    measured_intervals: int = 1,
) -> int:
    """Compute exact scored session allowance L = max(K, min(2^31-1, R_warm * W + N * M))."""
    require_integer(round_work, 1, TRAIN_SESSION_SAFETY_BOUND, "W")
    require_integer(warm_round_count, 1, MAXIMUM_WARM_ROUNDS, "R_warm")
    require_integer(measured_work, 1, TRAIN_SESSION_SAFETY_BOUND, "N")
    require_integer(cycle_length, 1, MAXIMUM_CYCLIC_TRAIN_PAIRS, "K")
    requested = warm_round_count * round_work + measured_work * measured_intervals
    return max(cycle_length, min(TRAIN_SESSION_SAFETY_BOUND, requested))


def scored_start_counts(frozen: JsonObject, budget: TrainTimeBudget, ordinal: int) -> JsonObject:
    """Derive exact per-start scored counts from frozen calibration and declared schedule."""
    if ordinal < 0 or ordinal >= budget.starts_per_point:
        raise BenchmarkError(
            "BENCH_SESSION_REPLAY", "scored start ordinal exceeds declared start schedule"
        )
    intervals_in_start = budget.interval_schedule[ordinal]
    limit = scored_work_limit(
        int(str(frozen["W"])),
        int(str(frozen["R_warm"])),
        int(str(frozen["N"])),
        budget.cycle_length,
        measured_intervals=intervals_in_start,
    )
    return {
        "session_work_limit": limit,
        "warm_round_work_count": frozen["W"],
        "warm_round_count": frozen["R_warm"],
        "measured_work_count": frozen["N"],
        "measured_interval_count": intervals_in_start,
    }
