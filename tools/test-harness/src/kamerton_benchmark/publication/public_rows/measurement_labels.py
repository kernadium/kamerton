"""Closed measurement label codes, check-note identifiers, and plain-English reason tables."""

from __future__ import annotations

from ...time_budget.time_budget_core import (
    LATER_START_FAILURE_REASONS,
    POINT_WALL_TIME_LIMIT_REASON,
)
from ...training_timing.forward_skip import (
    FORWARD_SKIP_REASON_CODE,
    FORWARD_SKIP_ROW_TEXT,
)

DID_NOT_FINISH_WITHIN_TIME_BUDGET_REASON = "did_not_finish_within_time_budget"
NOT_ATTEMPTED_AT_THIS_SIZE_REASON = FORWARD_SKIP_REASON_CODE
SCALING_NOT_ASSESSED_NOTE = "scaling_check_not_assessed"
SCALING_OUTSIDE_BAND_NOTE = "scaling_outside_band"
WARMUP_NOT_ASSESSED_NOTE = "warmup_stability_not_assessed"
PARTIAL_ESTIMATE_NOTE = "partial_estimate"

LABEL_NOT_STEADY = "not_steady"
LABEL_WARMUP_DID_NOT_SETTLE = "warmup_did_not_settle"
LABEL_WARMUP_CUT_BY_TIME_CAP = "warmup_cut_by_time_cap"
LABEL_OUTSIDE_DOUBLING_BAND = "outside_doubling_band"
LABEL_PARTIAL = "partial"
LABEL_STARTS_DIFFERENT_RESULTS = "starts_gave_different_results"
LABEL_MACHINE_STATE_CHECK_FAILED = "machine_state_check_failed"
LABEL_MEMORY_RUN_FAILED = "memory_run_failed"

MEASUREMENT_LABEL_ORDER: tuple[str, ...] = (
    LABEL_NOT_STEADY,
    LABEL_WARMUP_DID_NOT_SETTLE,
    LABEL_WARMUP_CUT_BY_TIME_CAP,
    LABEL_OUTSIDE_DOUBLING_BAND,
    LABEL_PARTIAL,
    LABEL_STARTS_DIFFERENT_RESULTS,
    LABEL_MACHINE_STATE_CHECK_FAILED,
    LABEL_MEMORY_RUN_FAILED,
)
MEASUREMENT_LABEL_TEXT: dict[str, str] = {
    LABEL_NOT_STEADY: "not steady",
    LABEL_WARMUP_DID_NOT_SETTLE: "warm-up did not settle",
    LABEL_WARMUP_CUT_BY_TIME_CAP: "warm-up cut by the time cap",
    LABEL_OUTSIDE_DOUBLING_BAND: "outside the doubling band",
    LABEL_PARTIAL: "partial",
    LABEL_STARTS_DIFFERENT_RESULTS: "starts gave different results",
    LABEL_MACHINE_STATE_CHECK_FAILED: "machine state check failed",
    LABEL_MEMORY_RUN_FAILED: "memory run failed",
}

PARTIAL_STOP_LIMITS = (
    frozenset(
        {
            "scored_run_budget_seconds",
            POINT_WALL_TIME_LIMIT_REASON,
            "retained_evidence",
            "work_allowance",
            "step_safety_limit",
        }
    )
    | LATER_START_FAILURE_REASONS
)

NO_BUNDLE_REASONS = frozenset(
    {
        "no_run",
        "unsupported",
        "out_of_memory",
        "timeout",
        "measurement_unavailable",
        NOT_ATTEMPTED_AT_THIS_SIZE_REASON,
    }
)
REASON_DESCRIPTIONS = {
    "no_run": "no run was recorded",
    "unsupported": "the route does not support the point",
    "out_of_memory": "out of memory",
    "timeout": "time limit reached",
    DID_NOT_FINISH_WITHIN_TIME_BUDGET_REASON: "did not finish within the time budget",
    NOT_ATTEMPTED_AT_THIS_SIZE_REASON: FORWARD_SKIP_ROW_TEXT,
    "measurement_unavailable": "no usable measurement",
    "failed_machine_fitness": "machine fitness checks failed",
    "failed_warmup_stability": "warm-up stability check failed",
    "failed_precision": "precision check failed",
    "failed_repeatability": "cross-start repeatability mismatch",
    "failed_plan_limits": "run stayed outside plan limits",
    "failed_checks": "benchmark checks failed",
}

__all__ = [
    "DID_NOT_FINISH_WITHIN_TIME_BUDGET_REASON",
    "LABEL_MACHINE_STATE_CHECK_FAILED",
    "LABEL_MEMORY_RUN_FAILED",
    "LABEL_NOT_STEADY",
    "LABEL_OUTSIDE_DOUBLING_BAND",
    "LABEL_PARTIAL",
    "LABEL_STARTS_DIFFERENT_RESULTS",
    "LABEL_WARMUP_CUT_BY_TIME_CAP",
    "LABEL_WARMUP_DID_NOT_SETTLE",
    "MEASUREMENT_LABEL_ORDER",
    "MEASUREMENT_LABEL_TEXT",
    "NOT_ATTEMPTED_AT_THIS_SIZE_REASON",
    "NO_BUNDLE_REASONS",
    "PARTIAL_ESTIMATE_NOTE",
    "PARTIAL_STOP_LIMITS",
    "REASON_DESCRIPTIONS",
    "SCALING_NOT_ASSESSED_NOTE",
    "SCALING_OUTSIDE_BAND_NOTE",
    "WARMUP_NOT_ASSESSED_NOTE",
]
