"""Preview eligibility checks and verified Git source binding for public result export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

from ...jsonio import (
    BenchmarkError,
    JsonObject,
    require_array,
    require_object,
    require_string,
)
from ...measurement.measurement_admission import authenticated_route_repeatability
from ...time_budget.time_budget_core import (
    MAXIMUM_POINT_WALL_TIME_LIMIT_SECONDS,
    MAXIMUM_SCORED_RUN_BUDGET_SECONDS,
    POINT_WALL_TIME_LIMIT_REASON,
    did_not_finish_within_budget_text,
)
from ..assessment import (
    has_blocked_fitness_failure,
    has_fitness_failure,
    refuse_changed_fitness_checks,
    refuse_standalone_cpu_build,
)
from .check_notes import PreviewAdmissionRequest, evaluate_preview_admission
from .measurement_validation import DID_NOT_FINISH_WITHIN_TIME_BUDGET_REASON
from .output_check import forward_repeatability_from_report
from .source import (
    bind_source_object_ids,
    bundle_source_commit,
    checkout_head_source,
    verified_bundle_source,
)

__all__ = [
    "PreviewEligibility",
    "PreviewEligibilityOptions",
    "bind_source_object_ids",
    "bundle_source_commit",
    "check_preview_eligibility",
    "checkout_head_source",
    "forward_declared_repeatable",
    "report_reason_code",
    "verified_bundle_source",
]

# Preview label covers non-activated publication (PUB-02/19) and ONLY the single
# operation-specific numerics-not-verified reason behind PUB-06/PUB-09.
_ALWAYS_EXEMPT_CRITERIA = frozenset({"PUB-02", "PUB-19"})
_QUALIFICATION_CRITERIA = frozenset({"PUB-06", "PUB-09"})
_REPEATABILITY_CRITERION = "PUB-13"
_PREVIEW_UNQUALIFIED_REASON_BY_OPERATION = {
    "forward": "inference_numerics_not_verified",
    "ordinary_train_session_completed_work_v1": "training_numerics_not_verified",
}


@dataclass(frozen=True, slots=True)
class PreviewEligibility:
    """Closed preview export eligibility result: failure code, budget, check note, or labels."""

    failed_reason: str | None = None
    check_note: JsonObject | None = None
    labels: tuple[str, ...] = ()
    budget_seconds: int | None = None
    forward_declared_repeatable: bool = False
    machine_state_failures: tuple[str, ...] = ()
    memory_run_failure: str | None = None


@dataclass(frozen=True, slots=True)
class PreviewEligibilityOptions:
    """Optional caller controls for preview eligibility checks."""

    allow_failed_checks: bool = False
    forward_declared_repeatable: bool = False


def forward_declared_repeatable(bundle: Path, raw: JsonObject, report: JsonObject) -> bool:
    """Authenticate PROTOCOL-001 repeatability when a forward bundle has mismatched cohorts."""
    if forward_repeatability_from_report(report, declared_repeatable=True) is None:
        return False
    requested = require_object(report.get("requested_execution"), "requested execution")
    raw_execution = raw.get("requested_execution")
    if raw_execution is not None and raw_execution != requested:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "raw and report requested_execution differ")
    return authenticated_route_repeatability(
        bundle, requested, require_object(raw.get("binding"), "binding")
    )


def _report_reasons(report: JsonObject) -> list[str]:
    raw_reason = report.get("reason")
    if not isinstance(raw_reason, str):
        return []
    return [part.strip() for part in raw_reason.split(";") if part.strip()]


_REASON_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("failed_machine_fitness", ("fitness", "mains", "load_average", "power_profile")),
    (
        "failed_warmup_stability",
        ("warmup_stability_not_observed", "warmup_unsettled", "warmup_cut_by_time_cap", "warmup"),
    ),
    ("failed_precision", ("precision_not_satisfied", "range_over_median_")),
    ("failed_repeatability", ("declared_repeatability_mismatch",)),
    (
        "failed_plan_limits",
        (
            "plan_limits",
            "step_safety_limit",
            "limit_wall_time",
            "limit_scored_run_budget",
            "limit_retained",
        ),
    ),
    ("unsupported", ("unsupported",)),
    ("out_of_memory", ("out_of_memory", "out of memory")),
    ("timeout", ("timeout", "wall_time", "load_compile_budget")),
)


def _reason_category(token: str) -> str:
    lowered = token.casefold()
    for category, needles in _REASON_RULES:
        if any(needle in lowered for needle in needles):
            return category
    return "failed_checks"


def _failed_check_reason_code(
    reasons: list[str], expected_reason: str | None, *, repeatability_failed: bool
) -> str:
    categories = {_reason_category(item) for item in reasons if item != expected_reason}
    if repeatability_failed:
        categories.add("failed_checks")
    if len(categories) == 1:
        return next(iter(categories))
    return "failed_checks"


def _partition_failed_criteria(assessment: JsonObject) -> tuple[list[str], list[str], bool]:
    if type(assessment.get("publishable")) is not bool:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "publication assessment must be explicit")
    criteria = require_array(assessment.get("criteria"), "publication criteria")
    if not criteria:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "publication assessment criteria are missing")
    blocked_hard: list[str] = []
    repeatability_codes: list[str] = []
    qualification_failed = False
    for entry in criteria:
        criterion = require_object(entry, "publication criterion")
        criterion_id = require_string(criterion.get("id"), "publication criterion id")
        if require_string(criterion.get("status"), "publication criterion status") != "failed":
            continue
        code = require_string(criterion.get("code"), "publication criterion code")
        if criterion_id in _ALWAYS_EXEMPT_CRITERIA:
            continue
        if criterion_id in _QUALIFICATION_CRITERIA:
            qualification_failed = True
        elif criterion_id == _REPEATABILITY_CRITERION:
            repeatability_codes.append(f"{criterion_id}:{code}")
        else:
            blocked_hard.append(f"{criterion_id}:{code}")
    return blocked_hard, repeatability_codes, qualification_failed


@dataclass(frozen=True, slots=True)
class _TimeBudgetOperationSpec:
    session_key: str
    speed_key: str


_TIME_BUDGET_OPERATIONS: dict[str, _TimeBudgetOperationSpec] = {
    "ordinary_train_session_completed_work_v1": _TimeBudgetOperationSpec(
        session_key="train_session",
        speed_key="training_speed",
    ),
    "forward": _TimeBudgetOperationSpec(
        session_key="forward_session",
        speed_key="inference_speed",
    ),
}


def _session_budget_for_limit(budget: JsonObject, limit: object) -> int | None:
    max_seconds = {
        "scored_run_budget_seconds": MAXIMUM_SCORED_RUN_BUDGET_SECONDS,
        POINT_WALL_TIME_LIMIT_REASON: MAXIMUM_POINT_WALL_TIME_LIMIT_SECONDS,
    }.get(str(limit))
    if max_seconds is None or not isinstance(limit, str):
        return None
    raw_val = budget.get(limit)
    if type(raw_val) is int and 1 <= raw_val <= max_seconds:
        return raw_val
    return None


def _did_not_finish_reasons_only(
    operation: str,
    limit_reason: object,
    budget_seconds: int,
    reasons: list[str],
    *,
    zero_intervals: bool = False,
) -> bool:
    """Confirm no unrelated benchmark check failure accompanies a time-budget stop."""
    if not reasons:
        return False
    if operation == "forward":
        allowed = {
            "inference_numerics_not_verified",
            "precision_not_satisfied",
            "unmeasurable_within_plan_limits",
            "scaling_check_not_assessed",
        }
        if zero_intervals:
            allowed.add("repeatability_not_assessed")
        return all(item in allowed for item in reasons)
    allowed = {
        "training_numerics_not_verified",
        "precision_not_satisfied",
        "unmeasurable_within_plan_limits",
        "finish_growth_not_assessed",
    }
    if zero_intervals:
        allowed.add("repeatability_not_assessed")
    if limit_reason in {"scored_run_budget_seconds", POINT_WALL_TIME_LIMIT_REASON}:
        allowed.add(did_not_finish_within_budget_text(budget_seconds))
    return all(item in allowed for item in reasons)


def _did_not_finish_budget_seconds(
    raw: JsonObject, report: JsonObject, operation: str, reasons: list[str]
) -> int | None:
    """Return the plan's stopping budget in seconds when a point ran out of time with no score."""
    parameters = raw.get("measurement_parameters")
    budget = parameters.get("session_time_budget") if isinstance(parameters, dict) else None
    spec = _TIME_BUDGET_OPERATIONS.get(operation)
    if not isinstance(budget, dict) or spec is None:
        return None
    session, speed = raw.get(spec.session_key), report.get(spec.speed_key)
    if (
        isinstance(session, dict)
        and session.get("outcome") == "unmeasurable_within_plan_limits"
        and isinstance(speed, dict)
        and speed.get("status") == "not_measured"
    ):
        limit_reason = session.get("limit_reason")
        budget_seconds = _session_budget_for_limit(budget, limit_reason)
        intervals = session.get("intervals")
        zero_intervals = isinstance(intervals, list) and not intervals
        if budget_seconds is not None and _did_not_finish_reasons_only(
            operation,
            limit_reason,
            budget_seconds,
            reasons,
            zero_intervals=zero_intervals,
        ):
            return budget_seconds
    return None


def _raise_ineligible(
    report: JsonObject,
    reasons: list[str],
    expected_reason: str | None,
    repeatability_codes: list[str],
    *,
    fitness_failed: bool,
) -> NoReturn:
    if fitness_failed:
        raise BenchmarkError(
            "BENCH_PUBLICATION_INELIGIBLE",
            f"result failed machine fitness check: {report.get('reason')}",
        )
    if repeatability_codes:
        raise BenchmarkError(
            "BENCH_PUBLICATION_INELIGIBLE",
            "bundle failed assessment criteria not covered by preview label: "
            + ", ".join(repeatability_codes),
        )
    extra = [item for item in reasons if item != expected_reason]
    detail = ", ".join(extra) if extra else "missing_unqualified_reason"
    raise BenchmarkError(
        "BENCH_PUBLICATION_INELIGIBLE",
        "bundle failed benchmark checks not covered by preview label: " + detail,
    )


def check_preview_eligibility(
    assessment: JsonObject,
    raw: JsonObject,
    report: JsonObject,
    operation: str,
    *,
    options: PreviewEligibilityOptions | None = None,
) -> PreviewEligibility:
    """Verify preview eligibility; return optional failure code, check note, or labels."""
    resolved = options or PreviewEligibilityOptions()
    refuse_changed_fitness_checks(raw)
    refuse_standalone_cpu_build(raw)
    blocked_hard, repeatability_codes, qualification_failed = _partition_failed_criteria(assessment)
    if blocked_hard:
        raise BenchmarkError(
            "BENCH_PUBLICATION_INELIGIBLE",
            "bundle failed assessment criteria not covered by preview label: "
            + ", ".join(blocked_hard),
        )
    reasons = _report_reasons(report)
    expected_reason = _PREVIEW_UNQUALIFIED_REASON_BY_OPERATION.get(operation)
    fitness_failed = has_fitness_failure(report)
    blocked_fitness = has_blocked_fitness_failure(report)
    if not fitness_failed and not repeatability_codes:
        did_not_finish_budget = _did_not_finish_budget_seconds(raw, report, operation, reasons)
        if did_not_finish_budget is not None:
            return PreviewEligibility(
                failed_reason=DID_NOT_FINISH_WITHIN_TIME_BUDGET_REASON,
                budget_seconds=did_not_finish_budget,
            )
    if not blocked_fitness:
        admission = evaluate_preview_admission(
            PreviewAdmissionRequest(
                raw=raw,
                report=report,
                operation=operation,
                reasons=reasons,
                expected_reason=expected_reason,
                repeatability_codes=repeatability_codes,
                forward_declared_repeatable=resolved.forward_declared_repeatable,
            )
        )
        if admission is not None:
            return PreviewEligibility(
                check_note=admission.check_note,
                labels=admission.labels,
                forward_declared_repeatable=resolved.forward_declared_repeatable,
                machine_state_failures=admission.machine_state_failures,
                memory_run_failure=admission.memory_run_failure,
            )
    invalid_unqualified = qualification_failed and (
        expected_reason is None or reasons != [expected_reason]
    )
    if not fitness_failed and not repeatability_codes and not invalid_unqualified:
        return PreviewEligibility(forward_declared_repeatable=resolved.forward_declared_repeatable)
    if resolved.allow_failed_checks:
        return PreviewEligibility(
            failed_reason=_failed_check_reason_code(
                reasons, expected_reason, repeatability_failed=bool(repeatability_codes)
            ),
            forward_declared_repeatable=resolved.forward_declared_repeatable,
        )
    _raise_ineligible(
        report,
        reasons,
        expected_reason,
        repeatability_codes,
        fitness_failed=fitness_failed,
    )


def report_reason_code(report: JsonObject) -> str:
    reason = str(report.get("reason", "")).casefold()
    if "unsupported" in reason:
        return "unsupported"
    if "out_of_memory" in reason or "out of memory" in reason:
        return "out_of_memory"
    if "timeout" in reason or "wall_time" in reason or "load_compile_budget" in reason:
        return "timeout"
    return "measurement_unavailable"
