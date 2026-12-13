"""Not-assessable check-note rules for single-forward scaling and slow single-step training."""

from __future__ import annotations

from collections.abc import Sequence

from ...jsonio import JsonObject
from ...time_budget.duration_schedule import session_interval_durations_ns
from ...time_budget.time_budget_core import WARM_END_REPLAYED_CALIBRATION
from .measurement_validation import SCALING_NOT_ASSESSED_NOTE, WARMUP_NOT_ASSESSED_NOTE

_NANOSECONDS_PER_SECOND = 1_000_000_000
_SCALING_EXEMPT_REASONS = frozenset(
    {"inference_numerics_not_verified", "scaling_check_not_assessed"}
)
_SLOW_TRAINING_EXEMPT_REASONS = frozenset({"training_numerics_not_verified", "scored_unqualified"})
_SLOW_TRAINING_UNSETTLED_REASONS = _SLOW_TRAINING_EXEMPT_REASONS | {"warmup_unsettled"}


def session_budget_record(entry: object) -> JsonObject | None:
    if not isinstance(entry, dict):
        return None
    sample = entry.get("sample")
    record = sample.get("session_time_budget") if isinstance(sample, dict) else None
    return record if isinstance(record, dict) else None


def precision_passed(report: JsonObject) -> bool:
    precision = report.get("precision")
    return isinstance(precision, dict) and precision.get("satisfies_precision_rule") is True


def expected_interval_count(raw: JsonObject) -> int | None:
    parameters = raw.get("measurement_parameters")
    sampling = parameters.get("sampling") if isinstance(parameters, dict) else None
    count = sampling.get("interval_count") if isinstance(sampling, dict) else None
    return count if type(count) is int and count >= 1 else None


def completed_interval_count(intervals: Sequence[object]) -> int | None:
    total = 0
    for entry in intervals:
        rec = session_budget_record(entry)
        if rec is None:
            return None
        if "measured_intervals_ns" in rec or "measured_duration_ns" in rec:
            total += len(session_interval_durations_ns(rec))
        else:
            total += 1
    return total


def scaling_status_not_assessed(report: JsonObject) -> bool:
    scaling = report.get("scaling_check")
    return (
        isinstance(scaling, dict)
        and scaling.get("status") == "not_assessed"
        and scaling.get("smaller") is None
        and scaling.get("larger") is None
    )


def single_calibration_run_exceeded_window(
    cal: JsonObject, raw: JsonObject, *, require_work_one: bool
) -> bool:
    parameters = raw.get("measurement_parameters")
    budget = parameters.get("session_time_budget") if isinstance(parameters, dict) else None
    target_ns = budget.get("target_duration_ns") if isinstance(budget, dict) else None
    runs = cal.get("runs")
    if type(target_ns) is not int or target_ns < 1 or not isinstance(runs, list):
        return False
    cal_runs = [run for run in runs if isinstance(run, dict) and run.get("phase") == "calibration"]
    if cal_runs:
        chosen = cal_runs
    elif require_work_one:
        chosen = [run for run in runs if isinstance(run, dict) and run.get("phase") == "ramp"]
    else:
        return False
    if len(chosen) != 1 or (require_work_one and chosen[0].get("work_count") != 1):
        return False
    duration = chosen[0].get("duration_ns")
    return type(duration) is int and duration >= target_ns


def single_forward_exceeded_window(cal: JsonObject, raw: JsonObject) -> bool:
    return single_calibration_run_exceeded_window(cal, raw, require_work_one=True)


def single_forward_scaling_note(
    raw: JsonObject, report: JsonObject, reasons: list[str]
) -> JsonObject | None:
    """Admit scaling_check_not_assessed only when one forward already exceeds the timing window."""
    if len(reasons) != len(_SCALING_EXEMPT_REASONS) or set(reasons) != _SCALING_EXEMPT_REASONS:
        return None
    session = raw.get("forward_session")
    expected_intervals = expected_interval_count(raw)
    if (
        not scaling_status_not_assessed(report)
        or not precision_passed(report)
        or not isinstance(session, dict)
        or session.get("outcome") != "scored"
        or session.get("limit_reason") is not None
        or expected_intervals is None
    ):
        return None
    cal = session_budget_record(session.get("calibration"))
    intervals = session.get("intervals")
    if (
        cal is None
        or cal.get("calibrated_work_count") != 1
        or cal.get("warm_end") != "stable"
        or cal.get("over_time_budget") is not None
        or not single_forward_exceeded_window(cal, raw)
        or not isinstance(intervals, list)
        or completed_interval_count(intervals) != expected_intervals
    ):
        return None
    for entry in intervals:
        rec = session_budget_record(entry)
        if (
            rec is None
            or rec.get("measured_work_count") != 1
            or rec.get("warm_end") != "stable"
            or rec.get("stop") != "policy_complete"
            or rec.get("over_time_budget") is not None
        ):
            return None
    return {"code": SCALING_NOT_ASSESSED_NOTE}


def _slow_training_interval_matches(entry: object) -> bool:
    rec = session_budget_record(entry)
    if (
        rec is None
        or rec.get("slow_single_step_mode") is not True
        or rec.get("warm_end") != WARM_END_REPLAYED_CALIBRATION
        or rec.get("warm_round_count") != 1
        or rec.get("warm_round_work_count") != 1
        or rec.get("measured_work_count") != 1
        or rec.get("stop") != "policy_complete"
        or rec.get("over_time_budget") is not None
    ):
        return False
    runs = rec.get("runs")
    if not isinstance(runs, list):
        return False
    warm_runs = [run for run in runs if isinstance(run, dict) and run.get("phase") == "warm"]
    measured_runs = [
        run for run in runs if isinstance(run, dict) and run.get("phase") == "measured"
    ]
    expected_measured = (
        len(session_interval_durations_ns(rec))
        if ("measured_intervals_ns" in rec or "measured_duration_ns" in rec)
        else 1
    )
    return (
        len(warm_runs) == 1
        and warm_runs[0].get("work_count") == 1
        and len(measured_runs) == expected_measured
        and all(run.get("work_count") == 1 for run in measured_runs)
    )


def _slow_training_calibration_exceeded(cal: JsonObject, warm_max_ns: int) -> bool:
    warm_rounds = cal.get("warm_rounds_ns")
    return (
        cal.get("slow_single_step_mode") is True
        and cal.get("warm_end") == "not_stable_at_maximum"
        and cal.get("over_time_budget") is None
        and isinstance(warm_rounds, list)
        and len(warm_rounds) == 1
        and type(warm_rounds[0]) is int
        and warm_rounds[0] >= warm_max_ns
    )


def slow_single_step_training_note(
    raw: JsonObject, report: JsonObject, reasons: list[str]
) -> JsonObject | None:
    """Admit slow single-step training when one step exceeds warm_maximum_ns with 1 warm step."""
    reason_set = set(reasons)
    if (
        len(reasons) != len(reason_set)
        or reason_set not in {_SLOW_TRAINING_EXEMPT_REASONS, _SLOW_TRAINING_UNSETTLED_REASONS}
        or not precision_passed(report)
    ):
        return None
    session = raw.get("train_session")
    expected_intervals = expected_interval_count(raw)
    parameters = raw.get("measurement_parameters")
    budget = parameters.get("session_time_budget") if isinstance(parameters, dict) else None
    warm_max_ns = budget.get("warm_maximum_ns") if isinstance(budget, dict) else None
    if (
        not isinstance(session, dict)
        or session.get("outcome") != "scored_unqualified"
        or session.get("limit_reason") is not None
        or expected_intervals is None
        or type(warm_max_ns) is not int
        or warm_max_ns < _NANOSECONDS_PER_SECOND
        or warm_max_ns % _NANOSECONDS_PER_SECOND != 0
    ):
        return None
    frozen = session.get("frozen")
    finish_growth = session.get("finish_growth_check")
    repeatability = session.get("repeatability_observation")
    cal = session_budget_record(session.get("calibration"))
    intervals = session.get("intervals")
    if (
        not isinstance(frozen, dict)
        or frozen.get("W") != 1
        or frozen.get("N") != 1
        or frozen.get("R_warm") != 1
        or not isinstance(finish_growth, dict)
        or finish_growth.get("status") != "not_applicable_single_step"
        or not isinstance(repeatability, dict)
        or repeatability.get("mismatch_observed") is not False
        or cal is None
        or not _slow_training_calibration_exceeded(cal, warm_max_ns)
        or not isinstance(intervals, list)
        or completed_interval_count(intervals) != expected_intervals
        or not all(_slow_training_interval_matches(entry) for entry in intervals)
    ):
        return None
    return {
        "code": WARMUP_NOT_ASSESSED_NOTE,
        "warm_threshold_seconds": warm_max_ns // _NANOSECONDS_PER_SECOND,
        "discarded_warm_steps": 1,
    }


__all__ = [
    "completed_interval_count",
    "expected_interval_count",
    "precision_passed",
    "scaling_status_not_assessed",
    "session_budget_record",
    "single_calibration_run_exceeded_window",
    "single_forward_exceeded_window",
    "single_forward_scaling_note",
    "slow_single_step_training_note",
]
