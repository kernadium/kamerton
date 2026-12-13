"""Fail-closed harness-observed training step-timing extractor (never engine-reported)."""

from __future__ import annotations

import re

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_integer,
    require_object,
    require_string,
)
from ..measurement.session_measurement import SESSION_TIMING_SCOPE
from ..statistics import decimal_text, median
from ..time_budget.duration_schedule import MAXIMUM_STARTS_PER_POINT
from ..train_session.parameters import (
    MAXIMUM_WARM_ROUNDS,
    TRAIN_SESSION_BASIS,
    TRAIN_SESSION_SAFETY_BOUND,
    TRAIN_SPEED_SCOPE,
)
from ..training_timing import TRAIN_SESSION_LABEL

_DECIMAL_TEXT = re.compile(r"^-?[0-9]+(?:\.[0-9]+)?\Z", re.ASCII)
_QUALIFICATIONS = frozenset({"qualified", "unqualified"})
_OUTCOMES = frozenset(
    {
        "scored",
        "scored_unqualified",
        "scored_outside_plan_limits",
        "unmeasurable_within_plan_limits",
    }
)
_LARGEST_NS = (1 << 63) - 1
_FORBIDDEN_ENGINE_TIMING_FIELDS = frozenset(
    {
        "steady_step_timing",
        "compile_and_warmup_ns",
        "session_load_time",
        "engine_reported_timing",
        "engine_timing",
        "step_timing_ms",
        "step_timing_ns",
    }
)


def _refuse_engine_reported_timing(report: JsonObject) -> None:
    forbidden = sorted(_FORBIDDEN_ENGINE_TIMING_FIELDS.intersection(report))
    if forbidden:
        raise BenchmarkError(
            "BENCH_ENGINE_REPORTED_TIMING",
            f"engine-reported timing field(s) forbidden: {', '.join(forbidden)}",
        )


def _require_decimal_text(value: JsonValue, description: str) -> str:
    text = require_string(value, description)
    if _DECIMAL_TEXT.fullmatch(text) is None:
        raise BenchmarkError("BENCH_FAIR_COMPARISON_TIMING", f"{description} must be decimal text")
    return text


def _require_bool(value: JsonValue, description: str) -> bool:
    if type(value) is not bool:
        raise BenchmarkError("BENCH_SCHEMA_TYPE", f"{description} must be a boolean")
    return value


def _extract_precision(report: JsonObject) -> tuple[str | None, JsonObject | None]:
    raw_precision = report.get("precision")
    if raw_precision is None:
        return None, None
    precision = require_object(raw_precision, "precision")
    median = _require_decimal_text(precision.get("median"), "precision.median")
    spread: JsonObject = {
        "minimum_ns": _require_decimal_text(precision.get("minimum"), "precision.minimum"),
        "maximum_ns": _require_decimal_text(precision.get("maximum"), "precision.maximum"),
        "range_over_median": _require_decimal_text(
            precision.get("range_over_median"), "precision.range_over_median"
        ),
        "within_precision_rule": _require_bool(
            precision.get("satisfies_precision_rule"), "precision.satisfies_precision_rule"
        ),
    }
    return median, spread


def _extract_frozen(train_session: JsonObject, *, has_estimates: bool) -> JsonObject | None:
    raw_frozen = train_session.get("frozen")
    if raw_frozen is None:
        if has_estimates:
            raise BenchmarkError(
                "BENCH_FAIR_COMPARISON_TIMING",
                "train_session.frozen is required for scored training session intervals",
            )
        return None
    frozen = require_object(raw_frozen, "train_session.frozen")
    return {
        "W": require_integer(
            frozen.get("W"), 1, TRAIN_SESSION_SAFETY_BOUND, "train_session.frozen.W"
        ),
        "R_warm": require_integer(
            frozen.get("R_warm"), 1, MAXIMUM_WARM_ROUNDS, "train_session.frozen.R_warm"
        ),
        "N": require_integer(
            frozen.get("N"), 1, TRAIN_SESSION_SAFETY_BOUND, "train_session.frozen.N"
        ),
        "L": require_integer(
            frozen.get("L"), 1, TRAIN_SESSION_SAFETY_BOUND, "train_session.frozen.L"
        ),
    }


def _scored_records(train_session: JsonObject) -> list[JsonObject]:
    intervals = require_array(train_session.get("intervals"), "train_session.intervals")
    if len(intervals) > MAXIMUM_STARTS_PER_POINT:
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_TIMING", "train_session.intervals exceeds maximum start count"
        )
    records: list[JsonObject] = []
    for index, item in enumerate(intervals):
        entry = require_object(item, f"train_session.intervals[{index}]")
        sample = require_object(entry.get("sample"), f"train_session.intervals[{index}].sample")
        records.append(
            require_object(
                sample.get("session_time_budget"),
                f"train_session.intervals[{index}].sample.session_time_budget",
            )
        )
    return records


def _extract_warmup(
    train_session: JsonObject, frozen: JsonObject | None, records: list[JsonObject]
) -> JsonObject:
    cal = train_session.get("calibration")
    cal_rec: JsonObject | None = None
    if cal is not None:
        cal_sample = require_object(
            require_object(cal, "train_session.calibration").get("sample"), "calibration sample"
        )
        cal_rec = require_object(cal_sample.get("session_time_budget"), "calibration record")
    all_records = ([cal_rec] if cal_rec is not None else []) + records
    stable_sessions = sum(1 for rec in records if rec.get("warm_stable") is True)
    cal_stable = cal_rec is not None and cal_rec.get("warm_end") == "stable"
    slowdown_flagged = any(
        isinstance(rec.get("warm_slowdown"), dict)
        and require_object(rec["warm_slowdown"], "warm_slowdown").get("flagged") is True
        for rec in all_records
    )
    return {
        "round_work_count": None if frozen is None else frozen["W"],
        "round_count": None if frozen is None else frozen["R_warm"],
        "stable": bool(cal_stable and records and stable_sessions == len(records)),
        "stable_sessions": stable_sessions,
        "total_sessions": len(records),
        "slowdown_flagged": slowdown_flagged,
    }


def _extract_load_and_finish(
    train_session: JsonObject, records: list[JsonObject]
) -> tuple[JsonObject | None, JsonObject | None]:
    if not records:
        return None, None
    loads = [
        require_integer(rec.get("load_to_ready_ns"), 1, _LARGEST_NS, "load_to_ready_ns")
        for rec in records
    ]
    finishes = [
        require_integer(rec.get("finish_duration_ns"), 1, _LARGEST_NS, "finish_duration_ns")
        for rec in records
    ]
    load_summary: JsonObject = {
        "median_ns": decimal_text(median(loads)),
        "minimum_ns": min(loads),
        "maximum_ns": max(loads),
        "session_count": len(loads),
    }
    growth = require_object(
        train_session.get("finish_growth_check"), "train_session.finish_growth_check"
    )
    raw_ref = growth.get("reference_finish_duration_ns")
    ref_ns = (
        None
        if raw_ref is None
        else require_integer(raw_ref, 1, _LARGEST_NS, "reference_finish_duration_ns")
    )
    raw_ratio = growth.get("finish_growth_ratio")
    ratio_text = (
        None if raw_ratio is None else _require_decimal_text(raw_ratio, "finish_growth_ratio")
    )
    finish_summary: JsonObject = {
        "median_ns": decimal_text(median(finishes)),
        "minimum_ns": min(finishes),
        "maximum_ns": max(finishes),
        "session_count": len(finishes),
        "reference_duration_ns": ref_ns,
        "finish_growth_ratio": ratio_text,
    }
    return load_summary, finish_summary


def _extract_training_inputs(train_session: JsonObject) -> JsonObject:
    inputs = require_object(train_session.get("training_inputs"), "train_session.training_inputs")
    batch_count = require_integer(
        inputs.get("batch_count"), 1, TRAIN_SESSION_SAFETY_BOUND, "training_inputs.batch_count"
    )
    distinct_examples = require_integer(
        inputs.get("distinct_example_count"),
        batch_count,
        _LARGEST_NS,
        "training_inputs.distinct_example_count",
    )
    input_bytes = require_integer(
        inputs.get("input_byte_count"), 1, _LARGEST_NS, "training_inputs.input_byte_count"
    )
    return {
        "distinct_example_count": distinct_examples,
        "batch_count": batch_count,
        "input_byte_count": input_bytes,
    }


def extract_training_step_times(report: JsonObject) -> JsonObject:
    """Extract harness-observed ordinary_train_session_completed_work_v1 step_times record."""
    _refuse_engine_reported_timing(report)
    raw_estimates = require_array(
        report.get("interval_estimates_ns_per_step"), "interval_estimates_ns_per_step"
    )
    if len(raw_estimates) > MAXIMUM_STARTS_PER_POINT:
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_TIMING",
            "interval_estimates_ns_per_step exceeds maximum interval count",
        )
    estimates: list[JsonValue] = [
        _require_decimal_text(item, f"interval_estimates_ns_per_step[{index}]")
        for index, item in enumerate(raw_estimates)
    ]
    precision_median, spread = _extract_precision(report)
    speed_median: str | None = None
    raw_speed = report.get("training_speed")
    if isinstance(raw_speed, dict) and raw_speed.get("status") == "observed":
        speed_median = _require_decimal_text(raw_speed.get("median_ns"), "training_speed.median_ns")
    median_step = speed_median if speed_median is not None else precision_median
    if median_step is not None and not estimates:
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_TIMING",
            "median step time cannot be reported when interval_estimates_ns_per_step is empty",
        )
    train_session = require_object(report.get("train_session"), "train_session")
    outcome = require_string(train_session.get("outcome"), "train_session.outcome")
    if outcome not in _OUTCOMES:
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_TIMING", f"unsupported train_session.outcome {outcome!r}"
        )
    frozen = _extract_frozen(train_session, has_estimates=bool(estimates))
    records = _scored_records(train_session)
    load_summary, finish_summary = _extract_load_and_finish(train_session, records)
    qualification = require_string(report.get("qualification"), "qualification")
    if qualification not in _QUALIFICATIONS:
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_TIMING",
            f"qualification must be 'qualified' or 'unqualified', got {qualification!r}",
        )
    qualification_reason = require_string(report.get("reason"), "reason")
    timing_scope = require_string(report.get("timing_scope"), "timing_scope")
    if timing_scope != SESSION_TIMING_SCOPE:
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_TIMING",
            f"timing_scope must be {SESSION_TIMING_SCOPE!r}, got {timing_scope!r}",
        )
    training_speed_scope = require_string(
        report.get("training_speed_scope"), "training_speed_scope"
    )
    if training_speed_scope != TRAIN_SPEED_SCOPE:
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_TIMING",
            f"training_speed_scope must be {TRAIN_SPEED_SCOPE!r}, got {training_speed_scope!r}",
        )
    return {
        "label": TRAIN_SESSION_LABEL,
        "compile_and_warmup_separated": True,
        "step_estimate_basis": TRAIN_SESSION_BASIS,
        "median_step_ns": median_step,
        "spread": spread,
        "step_estimates_ns": estimates,
        "warmup": _extract_warmup(train_session, frozen, records),
        "step_counts": frozen,
        "training_inputs": _extract_training_inputs(train_session),
        "load_to_ready_ns": load_summary,
        "finish_duration_ns": finish_summary,
        "outcome": outcome,
        "qualification": qualification,
        "qualification_reason": qualification_reason,
        "timing_scope": timing_scope,
        "training_speed_scope": training_speed_scope,
    }


__all__ = ["extract_training_step_times"]
