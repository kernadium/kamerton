"""Closed schema validation for public benchmark row measurements, labels, and check notes."""

from __future__ import annotations

from decimal import Decimal

from ...jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_exact_fields,
    require_object,
    require_sha256,
    require_string,
)
from ...machine.measurement_fitness import (
    KEEP_TIME_FITNESS_REASONS,
    ordered_machine_state_check_failures,
)
from ...machine.measurement_memory import MEMORY_RUN_FAILURE_CAUSES
from ...time_budget.duration_schedule import MAXIMUM_STARTS_PER_POINT
from ...time_budget.time_budget_core import (
    MAXIMUM_POINT_WALL_TIME_LIMIT_SECONDS,
    MAXIMUM_SCORED_RUN_BUDGET_SECONDS,
    POINT_WALL_TIME_LIMIT_REASON,
)
from .measurement_labels import (
    DID_NOT_FINISH_WITHIN_TIME_BUDGET_REASON,
    LABEL_MACHINE_STATE_CHECK_FAILED,
    LABEL_MEMORY_RUN_FAILED,
    LABEL_NOT_STEADY,
    LABEL_OUTSIDE_DOUBLING_BAND,
    LABEL_PARTIAL,
    LABEL_STARTS_DIFFERENT_RESULTS,
    LABEL_WARMUP_CUT_BY_TIME_CAP,
    LABEL_WARMUP_DID_NOT_SETTLE,
    MEASUREMENT_LABEL_ORDER,
    MEASUREMENT_LABEL_TEXT,
    NO_BUNDLE_REASONS,
    NOT_ATTEMPTED_AT_THIS_SIZE_REASON,
    PARTIAL_ESTIMATE_NOTE,
    PARTIAL_STOP_LIMITS,
    REASON_DESCRIPTIONS,
    SCALING_NOT_ASSESSED_NOTE,
    SCALING_OUTSIDE_BAND_NOTE,
    WARMUP_NOT_ASSESSED_NOTE,
)
from .output_check import MAX_PUBLIC_REPEAT_COUNT, parse_bounded_decimal

_VALID_LABELS = frozenset(MEASUREMENT_LABEL_ORDER)

_MEASURED_FIELDS = frozenset({"median", "unit", "spread_range_over_median", "repeat_count"})
_OPTIONAL_PREVIEW_FIELDS = frozenset(
    {
        "minimum",
        "maximum",
        "start_medians",
        "load_to_ready_ns",
        "load_to_ready_stage",
        "check_note",
        "labels",
        "machine_state_failures",
        "memory_run_failure",
    }
)
_OPTIONAL_UNUSABLE_LOAD_FIELDS = frozenset({"load_to_ready_ns", "load_to_ready_stage"})
_VALID_LOAD_TO_READY_STAGES = frozenset({"score", "calibration"})
_NOT_RUN_FIELDS = frozenset({"reason_code"})
_DID_NOT_FINISH_FIELDS = frozenset({"reason_code", "budget_seconds"})
_NOT_ATTEMPTED_AT_THIS_SIZE_FIELDS = frozenset({"reason_code", "forward_evidence"})
_PUBLIC_FORWARD_EVIDENCE_FIELDS = frozenset(
    {
        "forward_profile_id",
        "forward_pass_median_ns",
        "forward_pass_limit_seconds",
        "forward_report_sha256",
    }
)
_NS_PER_SECOND = Decimal(1_000_000_000)

_SCALING_NOTE_FIELDS = frozenset({"code"})
_SCALING_OUTSIDE_BAND_FIELDS = frozenset(
    {"code", "direction", "ratio", "minimum_ratio", "maximum_ratio"}
)
_SCALING_DIRECTIONS = frozenset({"below_band", "above_band"})
_WARMUP_NOTE_FIELDS = frozenset({"code", "warm_threshold_seconds", "discarded_warm_steps"})
_PARTIAL_NOTE_FIELDS = frozenset({"code", "completed_intervals", "planned_intervals", "stop_limit"})
_PARTIAL_BUDGET_NOTE_FIELDS = _PARTIAL_NOTE_FIELDS | {"budget_seconds"}
_BUDGET_STOP_MAX_SECONDS: dict[str, int] = {
    "scored_run_budget_seconds": MAXIMUM_SCORED_RUN_BUDGET_SECONDS,
    POINT_WALL_TIME_LIMIT_REASON: MAXIMUM_POINT_WALL_TIME_LIMIT_SECONDS,
}
_MAX_WARM_THRESHOLD_SECONDS = 86_400
_MAX_DISCARDED_WARM_STEPS = 4_096
_STEADINESS_LIMIT = Decimal("0.10")
_MIN_RANGE_INTERVALS = 2
_REASONS = frozenset(REASON_DESCRIPTIONS)


def _validate_start_medians(raw: JsonValue) -> None:
    entries = require_array(raw, "start medians")
    if not 1 <= len(entries) <= MAXIMUM_STARTS_PER_POINT:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "start_medians count is out of range")
    for entry in entries:
        parse_bounded_decimal(entry, "start median", strictly_positive=True)


def _validate_load_to_ready_ns(raw: JsonValue) -> None:
    entries = require_array(raw, "load to ready durations")
    if not 1 <= len(entries) <= MAXIMUM_STARTS_PER_POINT:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "load_to_ready_ns count is out of range")
    for entry in entries:
        parse_bounded_decimal(entry, "load to ready duration", strictly_positive=True)


def _validate_load_to_ready(measurements: JsonObject) -> None:
    has_ns = "load_to_ready_ns" in measurements
    has_stage = "load_to_ready_stage" in measurements
    if has_ns != has_stage:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "load_to_ready_ns and load_to_ready_stage must pair together"
        )
    if not has_ns:
        return
    stage = measurements["load_to_ready_stage"]
    if not isinstance(stage, str) or stage not in _VALID_LOAD_TO_READY_STAGES:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "load_to_ready_stage must be score or calibration"
        )
    _validate_load_to_ready_ns(measurements["load_to_ready_ns"])


def _validate_labels(raw: JsonValue, *, training: bool, note_code: str | None) -> tuple[str, ...]:
    entries = require_array(raw, "measurement labels")
    if not entries:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "measurement labels must be non-empty")
    codes: list[str] = []
    for entry in entries:
        if not isinstance(entry, str) or entry not in _VALID_LABELS:
            raise BenchmarkError("BENCH_PUBLIC_RESULT", "unknown measurement label code")
        codes.append(entry)
    ordered = [code for code in MEASUREMENT_LABEL_ORDER if code in codes]
    if len(codes) != len(set(codes)) or codes != ordered:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "measurement labels must be unique and in canonical order"
        )
    if LABEL_OUTSIDE_DOUBLING_BAND in codes and training:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "doubling-band label is forward-only")
    if LABEL_MEMORY_RUN_FAILED in codes and training:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "memory-run-failed label is forward-only")
    if LABEL_PARTIAL in codes and LABEL_NOT_STEADY in codes:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "partial estimate cannot carry a steadiness label"
        )
    if (LABEL_PARTIAL in codes) != (note_code == PARTIAL_ESTIMATE_NOTE):
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "partial label must pair with partial_estimate check_note"
        )
    if note_code == SCALING_OUTSIDE_BAND_NOTE and LABEL_OUTSIDE_DOUBLING_BAND not in codes:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "scaling_outside_band check_note requires outside_doubling_band label",
        )
    return tuple(codes)


def _validate_scaling_outside_band_note(note: JsonObject, *, training: bool) -> None:
    if training:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "scaling check note is forward-only")
    require_exact_fields(note, _SCALING_OUTSIDE_BAND_FIELDS, "public check note")
    direction = note["direction"]
    if not isinstance(direction, str) or direction not in _SCALING_DIRECTIONS:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "scaling direction is not reviewed")
    ratio = parse_bounded_decimal(note["ratio"], "scaling ratio", strictly_positive=True)
    minimum = parse_bounded_decimal(
        note["minimum_ratio"], "scaling minimum", strictly_positive=True
    )
    maximum = parse_bounded_decimal(
        note["maximum_ratio"], "scaling maximum", strictly_positive=True
    )
    if minimum >= maximum:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "scaling band minimum must be below maximum")
    if direction == "below_band" and ratio >= minimum:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "below_band ratio must be below minimum")
    if direction == "above_band" and ratio <= maximum:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "above_band ratio must be above maximum")


def _validate_partial_estimate_note(note: JsonObject, *, repeats: int) -> None:
    stop_limit = note.get("stop_limit")
    if not isinstance(stop_limit, str) or stop_limit not in PARTIAL_STOP_LIMITS:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "partial estimate stop_limit is not reviewed")
    expected = (
        _PARTIAL_BUDGET_NOTE_FIELDS
        if stop_limit in _BUDGET_STOP_MAX_SECONDS
        else _PARTIAL_NOTE_FIELDS
    )
    require_exact_fields(note, expected, "public check note")
    completed = note["completed_intervals"]
    planned = note["planned_intervals"]
    if (
        type(completed) is not int
        or type(planned) is not int
        or not 1 <= completed < planned <= MAX_PUBLIC_REPEAT_COUNT
    ):
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "partial estimate interval counts are invalid")
    if completed != repeats:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "partial estimate completed_intervals differs from repeat_count"
        )
    max_seconds = _BUDGET_STOP_MAX_SECONDS.get(stop_limit)
    if max_seconds is not None:
        budget_seconds = note["budget_seconds"]
        if type(budget_seconds) is not int or not 1 <= budget_seconds <= max_seconds:
            raise BenchmarkError("BENCH_PUBLIC_RESULT", "partial budget seconds is out of range")


def _validate_check_note(note: JsonObject, *, training: bool, repeats: int) -> str:
    code = note.get("code")
    if code == SCALING_NOT_ASSESSED_NOTE:
        if training:
            raise BenchmarkError("BENCH_PUBLIC_RESULT", "scaling check note is forward-only")
        require_exact_fields(note, _SCALING_NOTE_FIELDS, "public check note")
        return SCALING_NOT_ASSESSED_NOTE
    if code == SCALING_OUTSIDE_BAND_NOTE:
        _validate_scaling_outside_band_note(note, training=training)
        return SCALING_OUTSIDE_BAND_NOTE
    if code == WARMUP_NOT_ASSESSED_NOTE:
        if not training:
            raise BenchmarkError("BENCH_PUBLIC_RESULT", "warm-up check note is training-only")
        require_exact_fields(note, _WARMUP_NOTE_FIELDS, "public check note")
        threshold = note["warm_threshold_seconds"]
        discarded = note["discarded_warm_steps"]
        if type(threshold) is not int or not 1 <= threshold <= _MAX_WARM_THRESHOLD_SECONDS:
            raise BenchmarkError("BENCH_PUBLIC_RESULT", "warm threshold seconds is out of range")
        if type(discarded) is not int or not 1 <= discarded <= _MAX_DISCARDED_WARM_STEPS:
            raise BenchmarkError("BENCH_PUBLIC_RESULT", "discarded warm steps is out of range")
        return WARMUP_NOT_ASSESSED_NOTE
    if code == PARTIAL_ESTIMATE_NOTE:
        _validate_partial_estimate_note(note, repeats=repeats)
        return PARTIAL_ESTIMATE_NOTE
    raise BenchmarkError("BENCH_PUBLIC_RESULT", "unknown public preview check note")


def _validate_range(measurements: JsonObject, median_val: Decimal, repeats: int) -> None:
    if ("minimum" in measurements) != ("maximum" in measurements):
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "minimum and maximum must pair together")
    if "minimum" not in measurements:
        return
    if repeats < _MIN_RANGE_INTERVALS:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "minimum and maximum require at least two measured intervals"
        )
    minimum_val = parse_bounded_decimal(
        measurements["minimum"], "measurement minimum", strictly_positive=True
    )
    maximum_val = parse_bounded_decimal(
        measurements["maximum"], "measurement maximum", strictly_positive=True
    )
    if not minimum_val <= median_val <= maximum_val:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "measurement range must bracket measurement median"
        )


def _validate_label_details(measurements: JsonObject, labels: tuple[str, ...]) -> None:
    has_machine_label = LABEL_MACHINE_STATE_CHECK_FAILED in labels
    if ("machine_state_failures" in measurements) != has_machine_label:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "machine_state_failures must pair with machine_state_check_failed label",
        )
    if has_machine_label:
        entries = require_array(measurements["machine_state_failures"], "machine state failures")
        codes = [
            entry
            for entry in entries
            if isinstance(entry, str) and entry in KEEP_TIME_FITNESS_REASONS
        ]
        ordered = list(ordered_machine_state_check_failures(codes))
        if not entries or len(codes) != len(entries) or codes != ordered:
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT",
                "machine_state_failures must be unique reviewed codes in canonical order",
            )
    has_memory_label = LABEL_MEMORY_RUN_FAILED in labels
    if ("memory_run_failure" in measurements) != has_memory_label:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "memory_run_failure must pair with memory_run_failed label",
        )
    if has_memory_label:
        cause = measurements["memory_run_failure"]
        if not isinstance(cause, str) or cause not in MEMORY_RUN_FAILURE_CAUSES:
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT",
                "memory_run_failure must be a reviewed memory-run failure code",
            )


def _validate_preview_measurements(measurements: JsonObject, *, training: bool) -> None:
    expected_fields = _MEASURED_FIELDS | (_OPTIONAL_PREVIEW_FIELDS & measurements.keys())
    require_exact_fields(measurements, expected_fields, "public measurements")
    median_val = parse_bounded_decimal(
        measurements["median"], "measurement median", strictly_positive=True
    )
    expected_unit = "ns/training-step" if training else "ns/forward"
    if measurements["unit"] != expected_unit:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "measurement unit is not reviewed")
    repeats = measurements["repeat_count"]
    if type(repeats) is not int or not 1 <= repeats <= MAX_PUBLIC_REPEAT_COUNT:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "repeat count must be a positive integer")
    _validate_range(measurements, median_val, repeats)
    if "start_medians" in measurements:
        _validate_start_medians(measurements["start_medians"])
    _validate_load_to_ready(measurements)
    note_code = (
        _validate_check_note(
            require_object(measurements["check_note"], "public check note"),
            training=training,
            repeats=repeats,
        )
        if "check_note" in measurements
        else None
    )
    labels: tuple[str, ...] = ()
    if "labels" in measurements:
        labels = _validate_labels(measurements["labels"], training=training, note_code=note_code)
    elif note_code in {PARTIAL_ESTIMATE_NOTE, SCALING_OUTSIDE_BAND_NOTE}:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", f"{note_code} check_note requires matching measurement labels"
        )
    _validate_label_details(measurements, labels)
    if note_code == PARTIAL_ESTIMATE_NOTE:
        if measurements["spread_range_over_median"] is not None:
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT", "partial estimate cannot carry a steadiness spread verdict"
            )
    else:
        spread = parse_bounded_decimal(
            measurements["spread_range_over_median"],
            "measurement spread",
            strictly_positive=False,
        )
        if LABEL_NOT_STEADY in labels and spread <= _STEADINESS_LIMIT:
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT", "not_steady label requires spread above the 10% limit"
            )


def _validate_public_forward_evidence(evidence: JsonObject) -> None:
    require_exact_fields(evidence, _PUBLIC_FORWARD_EVIDENCE_FIELDS, "public forward evidence")
    require_string(evidence["forward_profile_id"], "forward profile id")
    require_sha256(
        evidence["forward_report_sha256"],
        "forward report sha256",
        error_code="BENCH_PUBLIC_RESULT",
    )
    limit_seconds = evidence["forward_pass_limit_seconds"]
    if (
        type(limit_seconds) is not int
        or not 1 <= limit_seconds <= MAXIMUM_SCORED_RUN_BUDGET_SECONDS
    ):
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "forward pass limit seconds is out of range")
    median_ns = parse_bounded_decimal(
        evidence["forward_pass_median_ns"], "forward pass median", strictly_positive=True
    )
    if median_ns <= Decimal(limit_seconds) * _NS_PER_SECOND:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "not_attempted_at_this_size requires forward_pass_median_ns strictly above limit",
        )


def _validate_non_preview_measurements(
    measurements: JsonObject, outcome: str, *, training: bool
) -> None:
    if (
        outcome == "did_not_run"
        and measurements.get("reason_code") == NOT_ATTEMPTED_AT_THIS_SIZE_REASON
    ):
        if not training:
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT", "not_attempted_at_this_size is training-only"
            )
        require_exact_fields(
            measurements, _NOT_ATTEMPTED_AT_THIS_SIZE_FIELDS, "public measurements"
        )
        _validate_public_forward_evidence(
            require_object(measurements["forward_evidence"], "public forward evidence")
        )
        return
    if (
        outcome == "ran_unusable"
        and measurements.get("reason_code") == DID_NOT_FINISH_WITHIN_TIME_BUDGET_REASON
    ):
        expected_fields = _DID_NOT_FINISH_FIELDS | (
            _OPTIONAL_UNUSABLE_LOAD_FIELDS & measurements.keys()
        )
        require_exact_fields(measurements, expected_fields, "public measurements")
        budget_seconds = measurements["budget_seconds"]
        if (
            type(budget_seconds) is not int
            or not 1 <= budget_seconds <= MAXIMUM_POINT_WALL_TIME_LIMIT_SECONDS
        ):
            raise BenchmarkError("BENCH_PUBLIC_RESULT", "time budget seconds is out of range")
    else:
        expected_fields = (
            _NOT_RUN_FIELDS | (_OPTIONAL_UNUSABLE_LOAD_FIELDS & measurements.keys())
            if outcome == "ran_unusable"
            else _NOT_RUN_FIELDS
        )
        require_exact_fields(measurements, expected_fields, "public measurements")
        allowed = (
            NO_BUNDLE_REASONS - {NOT_ATTEMPTED_AT_THIS_SIZE_REASON}
            if outcome == "did_not_run"
            else _REASONS
            - {DID_NOT_FINISH_WITHIN_TIME_BUDGET_REASON, NOT_ATTEMPTED_AT_THIS_SIZE_REASON}
        )
        if measurements["reason_code"] not in allowed:
            raise BenchmarkError("BENCH_PUBLIC_RESULT", "unknown did-not-run reason code")
    _validate_load_to_ready(measurements)


def validate_measurements(measurements: JsonObject, row: JsonObject, training: bool) -> None:
    """Validate closed public measurement payloads across preview, unusable, and not-run rows."""
    outcome = str(row["outcome"])
    if outcome == "preview":
        _validate_preview_measurements(measurements, training=training)
        if "labels" in measurements and LABEL_STARTS_DIFFERENT_RESULTS in require_array(
            measurements["labels"], "labels"
        ):
            output_check = require_object(row["output_check"], "public output check")
            rep = output_check.get("repeatability")
            if not isinstance(rep, dict) or rep.get("status") != "mismatched":
                raise BenchmarkError(
                    "BENCH_PUBLIC_RESULT",
                    "starts_gave_different_results label requires mismatched repeatability",
                )
        return
    _validate_non_preview_measurements(measurements, outcome, training=training)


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
    "validate_measurements",
]
