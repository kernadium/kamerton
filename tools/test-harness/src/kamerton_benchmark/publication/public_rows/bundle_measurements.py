"""Extract closed public measurement fields from verified forward and training reports."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ...forward_session.parameters import is_single_start_slow_calibration
from ...jsonio import JsonObject, JsonValue, require_array, require_object, require_string
from ...time_budget.duration_schedule import MAXIMUM_STARTS_PER_POINT
from .checks import PreviewEligibility, report_reason_code
from .measurement_validation import PARTIAL_ESTIMATE_NOTE

_MIN_RANGE_INTERVALS = 2


@dataclass(frozen=True, slots=True)
class BundleMeasurementProjection:
    """Projected measurement fields ready for PublicResultValues construction."""

    outcome: str
    median: str | None
    spread_range_over_median: str | None
    repeat_count: int
    not_run_reason: str | None = None
    check_note: JsonObject | None = None
    labels: tuple[str, ...] = ()
    budget_seconds: int | None = None
    minimum: str | None = None
    maximum: str | None = None
    start_medians: tuple[str, ...] | None = None
    load_to_ready_ns: tuple[str, ...] | None = None
    load_to_ready_stage: str | None = None
    machine_state_failures: tuple[str, ...] = ()
    memory_run_failure: str | None = None


def _extract_start_medians(report: JsonObject) -> tuple[str, ...] | None:
    summary = report.get("start_schedule_summary")
    if not isinstance(summary, dict):
        return None
    starts = summary.get("starts")
    if not isinstance(starts, list):
        return None
    medians: list[str] = []
    for entry in starts:
        if not isinstance(entry, dict):
            continue
        raw_median = entry.get("median_ns")
        if isinstance(raw_median, str):
            medians.append(raw_median)
    return tuple(medians) if medians else None


def _load_durations_for_stage(entries: list[JsonValue], stage: str) -> list[str]:
    durations: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if entry.get("stage") != stage or entry.get("status") != "observed":
            continue
        obs = entry.get("observation")
        if not isinstance(obs, dict):
            continue
        raw_ns = obs.get("duration_ns")
        if type(raw_ns) is int and raw_ns >= 1:
            durations.append(str(raw_ns))
    return durations


def _has_stage(entries: list[JsonValue], stage: str) -> bool:
    return any(isinstance(entry, dict) and entry.get("stage") == stage for entry in entries)


def _is_single_start_slow_forward(report: JsonObject) -> bool:
    metadata = report.get("forward_session")
    if not isinstance(metadata, dict):
        return False
    calibration = metadata.get("calibration")
    intervals = metadata.get("intervals")
    return (
        isinstance(calibration, dict)
        and isinstance(intervals, list)
        and not intervals
        and is_single_start_slow_calibration(calibration)
    )


def _extract_load_to_ready(
    report: JsonObject, *, unusable: bool = False
) -> tuple[tuple[str, ...] | None, str | None]:
    raw = report.get("load_to_ready")
    if not isinstance(raw, list):
        return None, None
    durations = _load_durations_for_stage(raw, "score")
    stage: str | None = "score" if durations else None
    if (
        not durations
        and not _has_stage(raw, "score")
        and (_is_single_start_slow_forward(report) or unusable)
    ):
        durations = _load_durations_for_stage(raw, "calibration")
        stage = "calibration" if durations else None
    if not durations or len(durations) > MAXIMUM_STARTS_PER_POINT:
        return None, None
    return tuple(durations), stage


def _optional_range(source: JsonObject, repeat_count: int) -> tuple[str | None, str | None]:
    if repeat_count < _MIN_RANGE_INTERVALS:
        return None, None
    raw_min = source.get("minimum_ns")
    raw_max = source.get("maximum_ns")
    if isinstance(raw_min, str) and isinstance(raw_max, str):
        return raw_min, raw_max
    return None, None


def _unusable_projection(
    report: JsonObject, reason: str, *, budget_seconds: int | None = None
) -> BundleMeasurementProjection:
    load_ns, load_stage = _extract_load_to_ready(report, unusable=True)
    return BundleMeasurementProjection(
        outcome="ran_unusable",
        median=None,
        spread_range_over_median=None,
        repeat_count=0,
        not_run_reason=reason,
        budget_seconds=budget_seconds,
        load_to_ready_ns=load_ns,
        load_to_ready_stage=load_stage,
    )


@dataclass(frozen=True, slots=True)
class _PreviewStats:
    median: str
    spread: str | None
    repeat_count: int
    bounds: tuple[str | None, str | None]


def _preview_projection(
    report: JsonObject,
    eligibility: PreviewEligibility,
    stats: _PreviewStats,
) -> BundleMeasurementProjection:
    load_ns, load_stage = _extract_load_to_ready(report)
    return BundleMeasurementProjection(
        outcome="preview",
        median=stats.median,
        spread_range_over_median=stats.spread,
        repeat_count=stats.repeat_count,
        check_note=eligibility.check_note,
        labels=eligibility.labels,
        minimum=stats.bounds[0],
        maximum=stats.bounds[1],
        start_medians=_extract_start_medians(report),
        load_to_ready_ns=load_ns,
        load_to_ready_stage=load_stage,
        machine_state_failures=eligibility.machine_state_failures,
        memory_run_failure=eligibility.memory_run_failure,
    )


def project_forward_measurements(
    report: JsonObject, eligibility: PreviewEligibility
) -> BundleMeasurementProjection:
    """Project verified forward report fields into closed public measurement values."""
    if eligibility.failed_reason is not None:
        return _unusable_projection(
            report, eligibility.failed_reason, budget_seconds=eligibility.budget_seconds
        )
    speed = require_object(report.get("inference_speed"), "inference speed")
    precision = report.get("precision")
    estimates = report.get("interval_estimates_ns_per_forward")
    is_partial = (
        eligibility.check_note is not None
        and eligibility.check_note.get("code") == PARTIAL_ESTIMATE_NOTE
    )
    if (
        speed.get("status") == "observed"
        and isinstance(estimates, list)
        and estimates
        and (is_partial or isinstance(precision, dict))
    ):
        median = require_string(speed.get("median_ns"), "median forward time")
        spread = (
            None
            if is_partial
            else require_string(
                require_object(precision, "precision").get("range_over_median"),
                "forward time spread",
            )
        )
        return _preview_projection(
            report,
            eligibility,
            _PreviewStats(median, spread, len(estimates), _optional_range(speed, len(estimates))),
        )
    return _unusable_projection(report, report_reason_code(report))


def project_training_measurements(
    report: JsonObject,
    eligibility: PreviewEligibility,
    *,
    extract_step_times: Callable[[JsonObject], JsonObject],
) -> BundleMeasurementProjection:
    """Project verified training report fields into closed public measurement values."""
    if eligibility.failed_reason is not None:
        return _unusable_projection(
            report, eligibility.failed_reason, budget_seconds=eligibility.budget_seconds
        )
    times = extract_step_times(report)
    estimates = require_array(times["step_estimates_ns"], "training step estimates")
    is_partial = (
        eligibility.check_note is not None
        and eligibility.check_note.get("code") == PARTIAL_ESTIMATE_NOTE
    )
    if times["median_step_ns"] is not None and estimates:
        median = require_string(times["median_step_ns"], "median training step")
        spread = (
            None
            if is_partial
            else require_string(
                require_object(times["spread"], "training spread")["range_over_median"],
                "training spread ratio",
            )
        )
        raw_speed = report.get("training_speed")
        bounds = (
            _optional_range(raw_speed, len(estimates))
            if isinstance(raw_speed, dict)
            else (None, None)
        )
        return _preview_projection(
            report,
            eligibility,
            _PreviewStats(median, spread, len(estimates), bounds),
        )
    return _unusable_projection(report, "measurement_unavailable")


@dataclass(frozen=True, slots=True)
class MeasurementDocumentInput:
    """Typed measurement inputs projected onto a public row's measurements object."""

    selected_outcome: str
    median: str | None
    unit: str
    spread_range_over_median: str | None
    repeat_count: int
    not_run_reason: str | None
    check_note: JsonObject | None
    labels: tuple[str, ...]
    budget_seconds: int | None
    minimum: str | None
    maximum: str | None
    start_medians: tuple[str, ...] | None
    load_to_ready_ns: tuple[str, ...] | None = None
    load_to_ready_stage: str | None = None
    forward_evidence: JsonObject | None = None
    machine_state_failures: tuple[str, ...] = ()
    memory_run_failure: str | None = None


def _load_to_ready_fields(spec: MeasurementDocumentInput) -> JsonObject:
    if spec.load_to_ready_ns is None:
        return (
            {"load_to_ready_stage": spec.load_to_ready_stage}
            if spec.load_to_ready_stage is not None
            else {}
        )
    loads: list[JsonValue] = list(spec.load_to_ready_ns)
    return {
        "load_to_ready_ns": loads,
        **(
            {"load_to_ready_stage": spec.load_to_ready_stage}
            if spec.load_to_ready_stage is not None
            else {}
        ),
    }


def build_measurements_document(spec: MeasurementDocumentInput) -> JsonObject:
    """Build the closed measurements mapping matching PublicResultValues."""
    load_fields = _load_to_ready_fields(spec)
    if spec.selected_outcome == "preview" and spec.median is not None:
        medians_list: list[JsonValue] | None = (
            list(spec.start_medians) if spec.start_medians is not None else None
        )
        label_list: list[JsonValue] | None = list(spec.labels) if spec.labels else None
        machine_failures: list[JsonValue] | None = (
            list(spec.machine_state_failures) if spec.machine_state_failures else None
        )
        return {
            "median": spec.median,
            "unit": spec.unit,
            "spread_range_over_median": spec.spread_range_over_median,
            "repeat_count": spec.repeat_count,
            **(
                {"minimum": spec.minimum, "maximum": spec.maximum}
                if spec.minimum and spec.maximum
                else {}
            ),
            **({"start_medians": medians_list} if medians_list is not None else {}),
            **load_fields,
            **({"check_note": spec.check_note} if spec.check_note is not None else {}),
            **({"labels": label_list} if label_list is not None else {}),
            **(
                {"machine_state_failures": machine_failures} if machine_failures is not None else {}
            ),
            **(
                {"memory_run_failure": spec.memory_run_failure}
                if spec.memory_run_failure is not None
                else {}
            ),
        }
    return {
        "reason_code": spec.not_run_reason or "no_run",
        **({"budget_seconds": spec.budget_seconds} if spec.budget_seconds is not None else {}),
        **load_fields,
        **(
            {"forward_evidence": spec.forward_evidence} if spec.forward_evidence is not None else {}
        ),
    }


__all__ = [
    "BundleMeasurementProjection",
    "MeasurementDocumentInput",
    "build_measurements_document",
    "project_forward_measurements",
    "project_training_measurements",
]
