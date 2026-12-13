"""Deferred single second attempts for timing points whose outcome a rerun can change.

All first attempts finish before any point gets a second attempt. Points flagged as not steady,
outside the doubling band, warm-up did not settle, machine state check failed, crash, failed setup,
or hang-limit stop receive one deferred second attempt. Points stopped by the scored-time limit,
whose warm-up was cut by the time cap, stopped by the outer point wall-time limit, whose separate
untimed memory run failed, or failing answer checks never receive a second attempt. The second
result is final even when worse, and remains linked to the preserved first attempt record and cause.
"""

from __future__ import annotations

import signal
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..jsonio import BenchmarkError, JsonObject
from ..machine.measurement_fitness import (
    KEEP_TIME_FITNESS_REASONS,
    ordered_machine_state_check_failures,
)
from ..time_budget.time_budget_core import (
    LATER_START_CRASHED_REASON,
    LATER_START_HUNG_REASON,
    LATER_START_OOM_REASON,
)
from ..train_session.parameters import STEP_SAFETY_LIMIT_REASON
from .busy_retries import MACHINE_BUSY, is_busy_refusal

RETRY_TRIGGER_NOT_STEADY = "not_steady"
RETRY_TRIGGER_OUTSIDE_DOUBLING_BAND = "outside_doubling_band"
RETRY_TRIGGER_WARMUP_DID_NOT_SETTLE = "warmup_did_not_settle"
RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED = "machine_state_check_failed"
RETRY_TRIGGER_CRASH = "crash"
RETRY_TRIGGER_FAILED_SETUP = "failed_setup"
RETRY_TRIGGER_HANG_LIMIT = "hang_limit"

RETRY_TRIGGERS = frozenset(
    {
        RETRY_TRIGGER_NOT_STEADY,
        RETRY_TRIGGER_OUTSIDE_DOUBLING_BAND,
        RETRY_TRIGGER_WARMUP_DID_NOT_SETTLE,
        RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED,
        RETRY_TRIGGER_CRASH,
        RETRY_TRIGGER_FAILED_SETUP,
        RETRY_TRIGGER_HANG_LIMIT,
    }
)
RETRY_FAILURE_TRIGGERS = frozenset(
    {
        RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED,
        RETRY_TRIGGER_CRASH,
        RETRY_TRIGGER_FAILED_SETUP,
        RETRY_TRIGGER_HANG_LIMIT,
    }
)
RETRY_TRIGGER_LABELS: dict[str, str] = {
    RETRY_TRIGGER_NOT_STEADY: "not steady",
    RETRY_TRIGGER_OUTSIDE_DOUBLING_BAND: "outside the doubling band",
    RETRY_TRIGGER_WARMUP_DID_NOT_SETTLE: "warm-up did not settle",
    RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED: "machine state check failed",
    RETRY_TRIGGER_CRASH: "crash",
    RETRY_TRIGGER_FAILED_SETUP: "failed setup",
    RETRY_TRIGGER_HANG_LIMIT: "hang limit",
}

_WRONG_ANSWER_ERROR_CODES = frozenset(
    {
        "BENCH_REFERENCE_CHECK",
        "BENCH_REFERENCE_ANSWER",
        "BENCH_REFERENCE_OUTSIDE_TOLERANCE",
        "BENCH_REFERENCE_NOT_ASSESSED",
        "BENCH_REFERENCE_NO_EVIDENCE",
        "BENCH_REFERENCE_WEIGHTS",
        "BENCH_REFERENCE_PROFILE",
        "BENCH_SAME_COMPUTATION",
        "BENCH_BASELINE_VERDICT",
        "BENCH_TRAIN_COUNT",
        "BENCH_CONFORMANCE",
    }
)
_WRONG_ANSWER_REASON_TOKENS = frozenset(
    {
        "declared_repeatability_mismatch",
        "reference_check_failed",
        "output_check_failed",
        "wrong_answer",
    }
)
_NEVER_RETRY_ERROR_CODES = frozenset(
    {
        "BENCH_DESCENDANT_CLEANUP",
        "BENCH_POINT_WALL_LIMIT",
        "BENCH_ENGINE_UNSUPPORTED",
        "BENCH_ENGINE_OUT_OF_MEMORY",
        "BENCH_ARGUMENTS",
        "BENCH_CANCELLED",
    }
)
_HANG_ERROR_CODES = frozenset(
    {
        "BENCH_SESSION_TIMEOUT",
        "BENCH_ENGINE_TIMEOUT",
        "BENCH_WORKER_TIMEOUT",
        "BENCH_SESSION_CLEANUP_TIMEOUT",
    }
)
_CRASH_ERROR_CODES = frozenset(
    {
        "BENCH_WORKER_CRASH",
        "BENCH_WORKER_EXIT",
        "BENCH_WORKER_IO",
        "BENCH_WORKER_PROTOCOL",
        "BENCH_SESSION_FRAME",
        "BENCH_SESSION_PROTOCOL",
        "BENCH_SESSION_COMPLETION",
        "BENCH_ENGINE_OUTPUT",
        "BENCH_RESULTS_EMPTY",
    }
)
_ENGINE_EXIT_ERROR_CODES = frozenset(
    {
        "BENCH_ENGINE_EXIT",
        "BENCH_SESSION_EOF",
        "BENCH_SESSION_IO",
        "BENCH_SESSION_ENGINE_EXIT",
    }
)
_SIGNAL_EXIT_BASE = 128
VALID_SIGNAL_NUMBERS = frozenset(int(sig) for sig in signal.valid_signals())
_FAILED_SETUP_ERROR_CODES = frozenset(
    {
        "BENCH_ENGINE_LAUNCH",
        "BENCH_ENGINE_BUILD",
        "BENCH_MEAS_BUILD",
        "BENCH_WORKER_START",
        "BENCH_SESSION_OPEN",
        "BENCH_COMPILE_CACHE",
        "BENCH_TUNING_FILL",
        "BENCH_TUNING_FILL_EMPTY",
        "BENCH_TUNING_FILL_INCOMPLETE",
        "BENCH_FITNESS_DEVICE",
        "BENCH_ROUTE_ENVIRONMENT",
        "BENCH_ROUTE_INPUT",
        "BENCH_ENGINE_EXECUTABLE",
        "BENCH_WORK_DIRECTORY",
    }
)
_MACHINE_STATE_REASON_TOKENS = KEEP_TIME_FITNESS_REASONS | frozenset(
    code.removeprefix("fitness_") for code in KEEP_TIME_FITNESS_REASONS
)
_LIMIT_STOP_OUTCOMES = frozenset({"scored_outside_plan_limits", "unmeasurable_within_plan_limits"})
_BLOCKED_REASON_TOKENS = frozenset(
    {
        "warmup_cut_by_time_cap",
        "point_wall_time_limit_seconds",
        "limit_point_wall_time_limit_seconds",
        "limit_scored_run_budget_seconds",
        "untimed_memory_run_failed",
    }
)
_BLOCKED_LIMIT_REASONS = frozenset(
    {
        "scored_run_budget_seconds",
        "point_wall_time_limit_seconds",
        "work_allowance",
        "retained_evidence",
        "calibration_incomplete",
        LATER_START_OOM_REASON,
    }
)
_HANG_REASON_TOKENS = frozenset(
    {"limit_step_safety_limit", STEP_SAFETY_LIMIT_REASON, f"limit_{LATER_START_HUNG_REASON}"}
)
_CRASH_REASON_TOKENS = frozenset({f"limit_{LATER_START_CRASHED_REASON}"})
_SCALING_OUTSIDE_STATUSES = frozenset({"below_band", "above_band"})


@dataclass(frozen=True, slots=True)
class ExitEvidence:
    """Structured process exit status and protocol failed-report validity."""

    exit_status: int | None = None
    has_valid_failed_report: bool = False


@dataclass(frozen=True, slots=True)
class AttemptOutcome[Payload]:
    """Result of one complete point attempt before deferred retry evaluation."""

    payload: Payload
    report: JsonObject | None
    error_code: str | None = None
    error_message: str | None = None
    reference_check: object = None
    exit_evidence: ExitEvidence | None = None


@dataclass(frozen=True, slots=True)
class PointAttemptResolution[Payload]:
    """Final attempt outcome linked to the preserved first attempt when a second ran."""

    final: AttemptOutcome[Payload]
    attempt_number: int
    retry_trigger: str | None = None
    prior_attempt: AttemptOutcome[Payload] | None = None


def _reason_tokens(report: JsonObject) -> set[str]:
    raw_reason = report.get("reason")
    if not isinstance(raw_reason, str):
        return set()
    return {part.strip() for part in raw_reason.split(";") if part.strip()}


def _session_metadata(report: JsonObject) -> JsonObject | None:
    for key in ("forward_session", "train_session"):
        candidate = report.get(key)
        if isinstance(candidate, dict):
            return candidate
    return None


def _session_warmup_cut_by_cap(session: JsonObject) -> bool:
    entries: list[object] = []
    cal = session.get("calibration")
    if isinstance(cal, dict):
        entries.append(cal)
    intervals = session.get("intervals")
    if isinstance(intervals, list):
        entries.extend(intervals)
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        sample = entry.get("sample")
        record = sample.get("session_time_budget") if isinstance(sample, dict) else None
        if isinstance(record, dict) and record.get("warm_end") == "warm_time_cap":
            return True
    return False


_PASSING_CHECK_STATUSES = frozenset({"passed", "within_tolerance", "ok"})


def _is_non_passing_reference_check(check: object) -> bool:
    if not isinstance(check, dict):
        return False
    if "outcome" in check and check.get("outcome") != "within_tolerance":
        return True
    if check.get("passed") is False:
        return True
    if "status" in check and check.get("status") not in _PASSING_CHECK_STATUSES:
        return True
    return "verdict" in check and check.get("verdict") not in _PASSING_CHECK_STATUSES


def _is_reference_error_code(error_code: str | None) -> bool:
    return error_code is not None and (
        error_code.startswith("BENCH_REFERENCE_") or error_code in _WRONG_ANSWER_ERROR_CODES
    )


def _is_step_safety_stop(session: JsonObject | None, tokens: set[str]) -> bool:
    return (
        session is not None
        and session.get("limit_reason") in {"step_safety_limit", LATER_START_HUNG_REASON}
    ) or bool(tokens & _HANG_REASON_TOKENS)


def _is_later_start_crash_stop(session: JsonObject | None, tokens: set[str]) -> bool:
    return (
        session is not None and session.get("limit_reason") == LATER_START_CRASHED_REASON
    ) or bool(tokens & _CRASH_REASON_TOKENS)


def _has_blocked_fitness_token(tokens: set[str]) -> bool:
    return any(
        token.casefold().startswith("fitness_") and token not in KEEP_TIME_FITNESS_REASONS
        for token in tokens
    )


def _is_retry_blocked(
    report: JsonObject,
    tokens: set[str],
    *,
    reference_check: object = None,
) -> bool:
    wrong_answer = (
        bool(tokens & _WRONG_ANSWER_REASON_TOKENS)
        or _is_non_passing_reference_check(reference_check)
        or _is_non_passing_reference_check(report.get("reference_check"))
        or _is_non_passing_reference_check(report.get("output_check"))
    )
    memory_observations = report.get("memory_observations")
    memory_run_failed = (
        isinstance(memory_observations, dict) and memory_observations.get("run_status") == "failed"
    )
    session = _session_metadata(report)
    if (
        wrong_answer
        or memory_run_failed
        or (tokens & _BLOCKED_REASON_TOKENS)
        or _has_blocked_fitness_token(tokens)
        or (session is not None and _session_warmup_cut_by_cap(session))
    ):
        return True
    if _is_step_safety_stop(session, tokens) or _is_later_start_crash_stop(session, tokens):
        return False
    return bool(tokens & _LIMIT_STOP_OUTCOMES) or (
        session is not None
        and (
            session.get("outcome") in _LIMIT_STOP_OUTCOMES
            or session.get("limit_reason") in _BLOCKED_LIMIT_REASONS
        )
    )


def _is_unsteady(report: JsonObject) -> bool:
    precision = report.get("precision")
    return (
        isinstance(precision, dict)
        and precision.get("satisfies_precision_rule") is False
        and precision.get("all_estimates_positive") is True
    )


def crash_signal_number(exit_status: int | None) -> int | None:
    """Return the valid OS signal number encoded by exit_status, or None if not a signal."""
    if type(exit_status) is not int:
        return None
    if exit_status < 0:
        sig = -exit_status
        return sig if sig in VALID_SIGNAL_NUMBERS else None
    if exit_status > _SIGNAL_EXIT_BASE:
        sig = exit_status - _SIGNAL_EXIT_BASE
        return sig if sig in VALID_SIGNAL_NUMBERS else None
    return None


def is_engine_exit_crash(evidence: ExitEvidence | None) -> bool:
    """True only for valid crash signals or exit 1 lacking a valid protocol failed report."""
    if evidence is None or type(evidence.exit_status) is not int:
        return False
    if crash_signal_number(evidence.exit_status) is not None:
        return True
    return evidence.exit_status == 1 and not evidence.has_valid_failed_report


def _is_retryable_fitness_error(error_code: str, error_message: str | None) -> bool:
    """True when BENCH_MEAS_FITNESS names only closed non-integrity machine-state failures."""
    if error_code != "BENCH_MEAS_FITNESS" or error_message is None:
        return False
    tokens = [part.strip() for part in error_message.replace(",", ";").split(";") if part.strip()]
    if not tokens:
        return False
    return all(token in _MACHINE_STATE_REASON_TOKENS for token in tokens) and bool(
        ordered_machine_state_check_failures(tokens)
    )


def _error_code_retry_trigger(
    error_code: str,
    error_message: str | None = None,
    *,
    exit_evidence: ExitEvidence | None = None,
) -> str | None:
    if error_code in _HANG_ERROR_CODES:
        return RETRY_TRIGGER_HANG_LIMIT
    if error_code in _CRASH_ERROR_CODES or (
        error_code in _ENGINE_EXIT_ERROR_CODES and is_engine_exit_crash(exit_evidence)
    ):
        return RETRY_TRIGGER_CRASH
    if error_code in _FAILED_SETUP_ERROR_CODES:
        return RETRY_TRIGGER_FAILED_SETUP
    if (
        error_code == MACHINE_BUSY
        or _is_retryable_fitness_error(error_code, error_message)
        or (
            error_message is not None and is_busy_refusal(BenchmarkError(error_code, error_message))
        )
    ):
        return RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED
    return None


def _report_retry_trigger(report: JsonObject, tokens: set[str]) -> str | None:
    session = _session_metadata(report)
    scaling = report.get("scaling_check")
    has_machine_failure = bool(tokens & _MACHINE_STATE_REASON_TOKENS) and not (
        _has_blocked_fitness_token(tokens)
    )
    candidates: tuple[tuple[bool, str], ...] = (
        (_is_step_safety_stop(session, tokens), RETRY_TRIGGER_HANG_LIMIT),
        (_is_later_start_crash_stop(session, tokens), RETRY_TRIGGER_CRASH),
        (has_machine_failure, RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED),
        (_is_unsteady(report), RETRY_TRIGGER_NOT_STEADY),
        (
            isinstance(scaling, dict) and scaling.get("status") in _SCALING_OUTSIDE_STATUSES,
            RETRY_TRIGGER_OUTSIDE_DOUBLING_BAND,
        ),
        (
            "warmup_unsettled" in tokens or "warmup_stability_not_observed" in tokens,
            RETRY_TRIGGER_WARMUP_DID_NOT_SETTLE,
        ),
    )
    return next((trigger for matched, trigger in candidates if matched), None)


def classify_retry_trigger(
    report: JsonObject | None,
    *,
    error_code: str | None = None,
    error_message: str | None = None,
    reference_check: object = None,
    exit_evidence: ExitEvidence | None = None,
) -> str | None:
    """Return the closed retry trigger when one deferred rerun can change the outcome."""
    if (
        _is_reference_error_code(error_code)
        or error_code in _NEVER_RETRY_ERROR_CODES
        or _is_non_passing_reference_check(reference_check)
    ):
        return None
    if report is not None:
        tokens = _reason_tokens(report)
        if _is_retry_blocked(report, tokens, reference_check=reference_check):
            return None
        if error_code is not None:
            return _error_code_retry_trigger(error_code, error_message, exit_evidence=exit_evidence)
        return _report_retry_trigger(report, tokens)
    if error_code is not None:
        return _error_code_retry_trigger(error_code, error_message, exit_evidence=exit_evidence)
    return None


def run_deferred_second_attempts[Item, Payload](
    items: Sequence[Item],
    execute_attempt: Callable[[Item, int], AttemptOutcome[Payload]],
    *,
    enabled: bool = True,
) -> list[PointAttemptResolution[Payload]]:
    """Run all first attempts first, then at most one deferred second attempt per eligible item.

    The second attempt is always final, even when worse than the first, and carries the first
    attempt intact in prior_attempt.
    """
    first_pass = [execute_attempt(item, 1) for item in items]
    resolutions: list[PointAttemptResolution[Payload]] = [
        PointAttemptResolution(final=outcome, attempt_number=1) for outcome in first_pass
    ]
    if not enabled:
        return resolutions
    for index, (item, first_outcome) in enumerate(zip(items, first_pass, strict=True)):
        trigger = classify_retry_trigger(
            first_outcome.report,
            error_code=first_outcome.error_code,
            error_message=first_outcome.error_message,
            reference_check=first_outcome.reference_check,
            exit_evidence=first_outcome.exit_evidence,
        )
        if trigger is None:
            continue
        second_outcome = execute_attempt(item, 2)
        resolutions[index] = PointAttemptResolution(
            final=second_outcome,
            attempt_number=2,
            retry_trigger=trigger,
            prior_attempt=first_outcome,
        )
    return resolutions


__all__ = [
    "RETRY_FAILURE_TRIGGERS",
    "RETRY_TRIGGERS",
    "RETRY_TRIGGER_CRASH",
    "RETRY_TRIGGER_FAILED_SETUP",
    "RETRY_TRIGGER_HANG_LIMIT",
    "RETRY_TRIGGER_LABELS",
    "RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED",
    "RETRY_TRIGGER_NOT_STEADY",
    "RETRY_TRIGGER_OUTSIDE_DOUBLING_BAND",
    "RETRY_TRIGGER_WARMUP_DID_NOT_SETTLE",
    "VALID_SIGNAL_NUMBERS",
    "AttemptOutcome",
    "ExitEvidence",
    "PointAttemptResolution",
    "classify_retry_trigger",
    "crash_signal_number",
    "is_engine_exit_crash",
    "run_deferred_second_attempts",
]
