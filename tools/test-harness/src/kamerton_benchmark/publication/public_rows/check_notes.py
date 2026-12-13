"""Verified preview label and check-note admission from replayed session evidence."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from ...forward_session.parameters import timed_forward_observations
from ...jsonio import BenchmarkError, JsonObject, require_array, require_object
from ...machine.measurement_fitness import (
    KEEP_TIME_FITNESS_REASONS,
    ordered_machine_state_check_failures,
)
from ...machine.measurement_memory import memory_run_failure_code
from ...repeatability.assessment import assess_samples
from ...time_budget.time_budget_core import (
    MAXIMUM_POINT_WALL_TIME_LIMIT_SECONDS,
    MAXIMUM_SCORED_RUN_BUDGET_SECONDS,
    POINT_WALL_TIME_LIMIT_REASON,
    collect_warmup_failure_reasons,
)
from ...train_session.parameters import STEP_SAFETY_LIMIT_REASON
from .check_note_rules import (
    completed_interval_count as _completed_interval_count,
)
from .check_note_rules import (
    expected_interval_count as _expected_interval_count,
)
from .check_note_rules import (
    scaling_status_not_assessed as _scaling_status_not_assessed,
)
from .check_note_rules import (
    session_budget_record as _session_budget_record,
)
from .check_note_rules import (
    single_calibration_run_exceeded_window as _single_calibration_run_exceeded_window,
)
from .check_note_rules import (
    single_forward_exceeded_window as _single_forward_exceeded_window,
)
from .check_note_rules import (
    single_forward_scaling_note as _single_forward_scaling_note,
)
from .check_note_rules import (
    slow_single_step_training_note as _slow_single_step_training_note,
)
from .measurement_validation import (
    LABEL_MACHINE_STATE_CHECK_FAILED,
    LABEL_MEMORY_RUN_FAILED,
    LABEL_NOT_STEADY,
    LABEL_OUTSIDE_DOUBLING_BAND,
    LABEL_PARTIAL,
    LABEL_STARTS_DIFFERENT_RESULTS,
    LABEL_WARMUP_CUT_BY_TIME_CAP,
    LABEL_WARMUP_DID_NOT_SETTLE,
    MEASUREMENT_LABEL_ORDER,
    PARTIAL_ESTIMATE_NOTE,
    PARTIAL_STOP_LIMITS,
    SCALING_OUTSIDE_BAND_NOTE,
    WARMUP_NOT_ASSESSED_NOTE,
)
from .output_check import forward_repeatability_from_report, parse_bounded_decimal

_MIN_REPEATABILITY_STARTS = 2
_SCALING_OUTSIDE_STATUSES = frozenset({"below_band", "above_band"})
_STEADINESS_LIMIT = Decimal("0.10")
_TIMED_OUTCOMES = frozenset({"scored", "scored_unqualified"})


@dataclass(frozen=True, slots=True)
class PreviewAdmission:
    """Verified check note and ordered measurement labels admitted for one preview row."""

    check_note: JsonObject | None = None
    labels: tuple[str, ...] = ()
    machine_state_failures: tuple[str, ...] = ()
    memory_run_failure: str | None = None


def _scaling_outside_band_note(report: JsonObject) -> tuple[JsonObject | None, str | None]:
    scaling = report.get("scaling_check")
    if not isinstance(scaling, dict):
        return None, None
    status = scaling.get("status")
    band = scaling.get("band")
    if (
        not isinstance(status, str)
        or status not in _SCALING_OUTSIDE_STATUSES
        or not isinstance(scaling.get("smaller"), dict)
        or not isinstance(scaling.get("larger"), dict)
        or not isinstance(band, dict)
    ):
        return None, None
    raw_ratio, raw_min, raw_max = (
        scaling.get("ratio"),
        band.get("minimum_ratio"),
        band.get("maximum_ratio"),
    )
    if not (isinstance(raw_ratio, str) and isinstance(raw_min, str) and isinstance(raw_max, str)):
        return None, None
    ratio = parse_bounded_decimal(raw_ratio, "scaling ratio", strictly_positive=True)
    minimum = parse_bounded_decimal(raw_min, "scaling minimum", strictly_positive=True)
    maximum = parse_bounded_decimal(raw_max, "scaling maximum", strictly_positive=True)
    if (status == "below_band" and ratio >= minimum) or (
        status == "above_band" and ratio <= maximum
    ):
        return None, None
    note: JsonObject = {
        "code": SCALING_OUTSIDE_BAND_NOTE,
        "direction": status,
        "ratio": raw_ratio,
        "minimum_ratio": raw_min,
        "maximum_ratio": raw_max,
    }
    return note, f"scaling_check_{status}"


def _partial_estimate_note(
    raw: JsonObject, report: JsonObject, session: JsonObject, operation: str
) -> tuple[JsonObject | None, set[str]]:
    estimates_key = (
        "interval_estimates_ns_per_forward"
        if operation == "forward"
        else "interval_estimates_ns_per_step"
    )
    planned = _expected_interval_count(raw)
    estimates = report.get(estimates_key)
    limit_reason = session.get("limit_reason")
    raw_intervals = session.get("intervals")
    intervals = (
        timed_forward_observations(session)
        if operation == "forward" and isinstance(raw_intervals, list)
        else raw_intervals
    )
    if (
        session.get("outcome") != "scored_outside_plan_limits"
        or report.get("precision") is not None
        or not isinstance(estimates, list)
        or planned is None
        or not isinstance(limit_reason, str)
        or limit_reason not in PARTIAL_STOP_LIMITS
        or not isinstance(intervals, list)
    ):
        return None, set()
    completed = _completed_interval_count(intervals)
    if completed is None or not 1 <= completed < planned or len(estimates) != completed:
        return None, set()
    note: JsonObject = {
        "code": PARTIAL_ESTIMATE_NOTE,
        "completed_intervals": completed,
        "planned_intervals": planned,
        "stop_limit": limit_reason,
    }
    budget_max = {
        "scored_run_budget_seconds": MAXIMUM_SCORED_RUN_BUDGET_SECONDS,
        POINT_WALL_TIME_LIMIT_REASON: MAXIMUM_POINT_WALL_TIME_LIMIT_SECONDS,
    }.get(limit_reason)
    if budget_max is not None:
        parameters = raw.get("measurement_parameters")
        budget = parameters.get("session_time_budget") if isinstance(parameters, dict) else None
        raw_sec = budget.get(limit_reason) if isinstance(budget, dict) else None
        if type(raw_sec) is not int or not 1 <= raw_sec <= budget_max:
            return None, set()
        note["budget_seconds"] = raw_sec
    explained = {
        "scored_outside_plan_limits",
        f"limit_{limit_reason}",
        f"measured_intervals_{completed}_of_{planned}",
    }
    # A stop explains the missing intervals, never missing repeatability evidence: a forward
    # not_assessed needs the verified lone start that a complete point needs too, which
    # evaluate_preview_admission checks for every forward point.
    if operation != "forward":
        explained.add("finish_growth_not_assessed")
        if limit_reason == "step_safety_limit":
            explained.add(STEP_SAFETY_LIMIT_REASON)
        rep = report.get("repeatability")
        obs = session.get("repeatability_observation")
        comparable_starts = obs.get("comparable_start_count") if isinstance(obs, dict) else None
        if (
            isinstance(rep, dict)
            and rep.get("status") == "not_assessed"
            and isinstance(obs, dict)
            and obs.get("comparison_status") == "not_assessed"
            and type(comparable_starts) is int
            and comparable_starts < _MIN_REPEATABILITY_STARTS
        ):
            explained.add("repeatability_not_assessed")
    return note, explained


def _session_warmup_records(session: JsonObject) -> list[JsonObject]:
    records: list[JsonObject] = []
    cal = _session_budget_record(session.get("calibration"))
    if cal is not None:
        records.append(cal)
    intervals = session.get("intervals")
    if isinstance(intervals, list):
        for entry in intervals:
            rec = _session_budget_record(entry)
            if rec is not None:
                records.append(rec)
    return records


def _collect_steadiness_label(
    raw: JsonObject,
    report: JsonObject,
    session: JsonObject,
    labels: set[str],
    explained: set[str],
) -> None:
    expected = _expected_interval_count(raw)
    intervals = session.get("intervals")
    precision = report.get("precision")
    if (
        expected is None
        or not isinstance(intervals, list)
        or _completed_interval_count(intervals) != expected
        or session.get("outcome") not in _TIMED_OUTCOMES
        or session.get("limit_reason") is not None
        or not isinstance(precision, dict)
        or precision.get("satisfies_precision_rule") is not False
        or precision.get("all_estimates_positive") is not True
    ):
        return
    raw_spread = precision.get("range_over_median")
    rule = precision.get("rule")
    max_ratio = rule.get("maximum_ratio") if isinstance(rule, dict) else None
    if not isinstance(raw_spread, str):
        return
    if parse_bounded_decimal(raw_spread, "spread", strictly_positive=False) <= _STEADINESS_LIMIT:
        return
    labels.add(LABEL_NOT_STEADY)
    explained.update({"precision_not_satisfied", "scored_unqualified"})
    if isinstance(max_ratio, str):
        explained.add(f"range_over_median_{raw_spread}_above_maximum_ratio_{max_ratio}")


def _collect_warmup_labels(
    session: JsonObject,
    reasons: list[str],
    labels: set[str],
    explained: set[str],
) -> None:
    mapped = set(collect_warmup_failure_reasons(_session_warmup_records(session)))
    if "warmup_cut_by_time_cap" in mapped and "warmup_cut_by_time_cap" in reasons:
        labels.add(LABEL_WARMUP_CUT_BY_TIME_CAP)
        explained.update({"warmup_cut_by_time_cap", "scored_unqualified"})
    if "warmup_unsettled" in mapped and "warmup_unsettled" in reasons:
        labels.add(LABEL_WARMUP_DID_NOT_SETTLE)
        explained.update({"warmup_unsettled", "scored_unqualified"})


def _collect_training_repeatability_label(
    session: JsonObject,
    labels: set[str],
    explained: set[str],
) -> bool:
    obs = session.get("repeatability_observation")
    if not isinstance(obs, dict):
        return False
    if obs.get("comparison_status") != "mismatch" or obs.get("mismatch_observed") is not True:
        return False
    if obs.get("declared_repeatable") is True:
        labels.add(LABEL_STARTS_DIFFERENT_RESULTS)
        explained.update(
            {
                "declared_repeatability_mismatch",
                "repeatability_mismatch_fix_required",
                "scored_unqualified",
            }
        )
        return True
    return False


def _collect_machine_check_label(
    reasons: list[str],
    collector: _AdmissionCollector,
) -> None:
    blocked = [
        item
        for item in reasons
        if item.casefold().startswith("fitness_") and item not in KEEP_TIME_FITNESS_REASONS
    ]
    admitted = ordered_machine_state_check_failures(
        [item for item in reasons if item in KEEP_TIME_FITNESS_REASONS]
    )
    if admitted and not blocked:
        collector.labels.add(LABEL_MACHINE_STATE_CHECK_FAILED)
        collector.explained.update(admitted)
        collector.explained.add("scored_unqualified")
        collector.machine_state_failures = admitted


def _collect_memory_run_failed_label(
    raw: JsonObject,
    reasons: list[str],
    collector: _AdmissionCollector,
) -> None:
    failure_code = memory_run_failure_code(raw)
    if "untimed_memory_run_failed" in reasons and failure_code is not None:
        collector.labels.add(LABEL_MEMORY_RUN_FAILED)
        collector.explained.update({"untimed_memory_run_failed", "scored_unqualified"})
        collector.memory_run_failure = failure_code


def _collect_forward_repeatability_label(
    report: JsonObject,
    collector: _AdmissionCollector,
    *,
    declared_repeatable: bool,
) -> tuple[bool, bool]:
    if forward_repeatability_from_report(report, declared_repeatable=declared_repeatable) is None:
        return False, False
    if declared_repeatable:
        collector.labels.add(LABEL_STARTS_DIFFERENT_RESULTS)
        collector.explained.update({"repeatability_mismatch_fix_required", "scored_unqualified"})
        return True, False
    collector.explained.add("repeatability_mismatch_fix_required")
    return False, True


def _verified_lone_forward_start(raw: JsonObject, report: JsonObject) -> bool:
    """True when a scored forward start has no equal-work start to be compared with.

    Each forward start decides its own warm-up length (MEAS-001 clause 10), so starts can
    complete different total work and fall into different cohorts, and a point stopped by a
    limit can have a single timed start. A start alone in its cohort leaves the point
    not_assessed, which is neither a mismatch nor a failed check: the time stays, with no
    repeatability label. The report's repeatability must equal the one re-derived from the
    scored starts, so missing evidence, a mismatch or fully comparable starts never count.
    """
    repeatability = report.get("repeatability")
    session = raw.get("forward_session")
    if (
        not isinstance(repeatability, dict)
        or repeatability.get("status") != "not_assessed"
        or not isinstance(session, dict)
    ):
        return False
    try:
        derived = assess_samples(
            [
                require_object(require_object(entry, "interval").get("sample"), "sample")
                for entry in timed_forward_observations(session)
            ]
        )
    except BenchmarkError:
        return False
    cohorts = require_array(derived["cohorts"], "repeatability cohorts")
    return derived == repeatability and any(
        len(require_array(require_object(cohort, "cohort")["execution_ids"], "execution ids")) == 1
        for cohort in cohorts
    )


@dataclass(frozen=True, slots=True)
class PreviewAdmissionRequest:
    """Inputs for evaluating verified preview check notes and measurement labels."""

    raw: JsonObject
    report: JsonObject
    operation: str
    reasons: list[str]
    expected_reason: str | None
    repeatability_codes: list[str]
    forward_declared_repeatable: bool = False


@dataclass(slots=True)
class _AdmissionCollector:
    labels: set[str]
    explained: set[str]
    check_note: JsonObject | None = None
    machine_state_failures: tuple[str, ...] = ()
    memory_run_failure: str | None = None


def _scaling_not_assessed_valid(cal: JsonObject, raw: JsonObject, report: JsonObject) -> bool:
    return _scaling_status_not_assessed(report) and (
        _single_forward_exceeded_window(cal, raw)
        or _single_calibration_run_exceeded_window(cal, raw, require_work_one=False)
    )


def _collect_forward_scaling_label(
    request: PreviewAdmissionRequest,
    session: JsonObject,
    collector: _AdmissionCollector,
) -> None:
    outside_note, scaling_reason = _scaling_outside_band_note(request.report)
    if outside_note is not None and scaling_reason is not None:
        collector.labels.add(LABEL_OUTSIDE_DOUBLING_BAND)
        collector.explained.add(scaling_reason)
        if collector.check_note is None:
            collector.check_note = outside_note
        return
    if "scaling_check_not_assessed" in request.reasons:
        cal = _session_budget_record(session.get("calibration"))
        if cal is not None and _scaling_not_assessed_valid(cal, request.raw, request.report):
            collector.explained.add("scaling_check_not_assessed")


def _not_assessable_note(
    request: PreviewAdmissionRequest, lone_forward_start: bool
) -> JsonObject | None:
    if request.operation == "forward":
        # A verified lone start's not_assessed needs no note or label of its own, so it never
        # hides the single-forward scaling note.
        reasons = [
            reason
            for reason in request.reasons
            if not (lone_forward_start and reason == "repeatability_not_assessed")
        ]
        return _single_forward_scaling_note(request.raw, request.report, reasons)
    if request.operation == "ordinary_train_session_completed_work_v1":
        return _slow_single_step_training_note(request.raw, request.report, request.reasons)
    return None


def evaluate_preview_admission(request: PreviewAdmissionRequest) -> PreviewAdmission | None:
    """Admit verified timed observations with closed check notes and/or measurement labels."""
    lone_forward_start = request.operation == "forward" and _verified_lone_forward_start(
        request.raw, request.report
    )
    if not request.repeatability_codes:
        not_assessable_note = _not_assessable_note(request, lone_forward_start)
        if not_assessable_note is not None:
            note_labels = (
                (LABEL_WARMUP_DID_NOT_SETTLE,)
                if (
                    not_assessable_note.get("code") == WARMUP_NOT_ASSESSED_NOTE
                    and "warmup_unsettled" in request.reasons
                )
                else ()
            )
            return PreviewAdmission(check_note=not_assessable_note, labels=note_labels)
    session_key = "forward_session" if request.operation == "forward" else "train_session"
    speed_key = "inference_speed" if request.operation == "forward" else "training_speed"
    session, speed = request.raw.get(session_key), request.report.get(speed_key)
    if (
        request.expected_reason is None
        or not isinstance(session, dict)
        or not isinstance(speed, dict)
        or speed.get("status") != "observed"
    ):
        return None
    collector = _AdmissionCollector(labels=set(), explained={request.expected_reason})
    partial_note, partial_explained = _partial_estimate_note(
        request.raw, request.report, session, request.operation
    )
    if partial_note is not None:
        collector.labels.add(LABEL_PARTIAL)
        collector.explained.update(partial_explained)
        collector.check_note = partial_note
    else:
        _collect_steadiness_label(
            request.raw, request.report, session, collector.labels, collector.explained
        )
    _collect_warmup_labels(session, request.reasons, collector.labels, collector.explained)
    _collect_machine_check_label(request.reasons, collector)
    if request.operation == "forward":
        _collect_forward_scaling_label(request, session, collector)
        _collect_memory_run_failed_label(request.raw, request.reasons, collector)
    undeclared_forward_mismatch = False
    if request.operation == "ordinary_train_session_completed_work_v1":
        declared_rep_mismatch = _collect_training_repeatability_label(
            session, collector.labels, collector.explained
        )
    else:
        declared_rep_mismatch, undeclared_forward_mismatch = _collect_forward_repeatability_label(
            request.report,
            collector,
            declared_repeatable=request.forward_declared_repeatable,
        )
    rep_explained = (
        declared_rep_mismatch
        or undeclared_forward_mismatch
        or (partial_note is not None and "repeatability_not_assessed" in collector.explained)
    )
    # A lone start explains a not_assessed status, never a failed repeatability criterion.
    if lone_forward_start:
        collector.explained.add("repeatability_not_assessed")
    if (request.repeatability_codes and not rep_explained) or (
        not collector.labels
        and not request.repeatability_codes
        and not undeclared_forward_mismatch
        and not lone_forward_start
    ):
        return None
    if not all(item in collector.explained for item in request.reasons):
        return None
    ordered = tuple(code for code in MEASUREMENT_LABEL_ORDER if code in collector.labels)
    return PreviewAdmission(
        check_note=collector.check_note,
        labels=ordered,
        machine_state_failures=collector.machine_state_failures,
        memory_run_failure=collector.memory_run_failure,
    )


__all__ = ["PreviewAdmission", "PreviewAdmissionRequest", "evaluate_preview_admission"]
