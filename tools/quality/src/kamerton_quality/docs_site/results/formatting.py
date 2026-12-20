"""Readable timing, spread, label, and output-check text for public preview benchmark results."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import ROUND_HALF_UP, Decimal

from kamerton_benchmark.forward_session.reference.words import (
    format_output_check,
    format_percent,
)
from kamerton_benchmark.jsonio import JsonObject, require_array, require_object
from kamerton_benchmark.machine.measurement_fitness import format_machine_state_check_causes
from kamerton_benchmark.machine.measurement_memory import MEMORY_RUN_FAILURE_CAUSES
from kamerton_benchmark.publication.public_rows.output_check import (
    FORWARD_OUTPUT_CHECK_SCOPE,
    TRAINING_OUTPUT_CHECK_SCOPE,
)
from kamerton_benchmark.publication.public_rows.validation import (
    LABEL_MACHINE_STATE_CHECK_FAILED,
    LABEL_MEMORY_RUN_FAILED,
    LABEL_OUTSIDE_DOUBLING_BAND,
    LABEL_PARTIAL,
    MEASUREMENT_LABEL_TEXT,
    PARTIAL_ESTIMATE_NOTE,
    SCALING_NOT_ASSESSED_NOTE,
    SCALING_OUTSIDE_BAND_NOTE,
    WARMUP_NOT_ASSESSED_NOTE,
)

FRAMING_SENTENCE = (
    "Each row measures this project's engine written with the named framework, "
    "so a slow row can reflect our own code."
)
RANKING_RULE_NOTE = (
    "Places count within one device among complete, unlabeled rows, and equal times share a "
    "place. Labeled rows and PyTorch comparison rows stay in each table where their times put "
    "them without a place; rows with no completed interval appear after timed rows with the "
    "reason."
)
PYTORCH_COMPARISON_NOTE = (
    "PyTorch rows are shown where their times put them, without a place, and marked as a "
    "comparison with PyTorch in eager mode, without its compiler, with this benchmark's BF16 "
    "and thread settings."
)
JAX_GPU_TRAINING_CACHE_NOTE = (
    "The scored starts of the JAX GPU training point share one compiled-code cache with its "
    "calibration start, so their warm-up can reuse the program that the calibration start "
    "compiled; the timed steps are not affected."
)
OUTPUT_CHECK_NOTE = (
    "Output check: compares the retained final forward outputs of checked timed sessions "
    "(not warm-up runs and not training) with the answer of the project's canonical reference "
    "implementation. A forward row passes the 10% check when its largest difference is at "
    "most 10% of the median size of the reference outputs over the network's 251 distinct "
    "examples; the 10% limit is the same at every batch size, and at batch 16,384 the batch "
    "repeats those 251 examples. The 10% check is reported separately from TOL-001: where "
    "TOL-001 derives a tolerance, that verdict is shown beside the 10% check; where TOL-001 "
    "gives no tolerance, the row states why. At batch 16,384 the tolerance is not derived, "
    "because that computation is too large."
)
TRAINING_CONFORMANCE_NOTE = (
    "On smaller cases, the conformance suite compares selected training outputs with stored "
    "reference answers. It does not verify a complete training scenario for any ranked engine."
)

_NS_PER_US = Decimal(1_000)
_NS_PER_MS = Decimal(1_000_000)
_MS_PER_S = Decimal(1_000)
_SECONDS_PER_HOUR = 3_600
_SECONDS_PER_MINUTE = 60
_STEADINESS_THRESHOLD = Decimal("0.1")
_PARTIAL_STOP_TEXT = {
    "retained_evidence": "retained evidence limit",
    "work_allowance": "work allowance limit",
    "step_safety_limit": "step safety limit",
}
_LATER_START_STOP_CLAUSES = {
    "later_start_crashed": "(stopped when a later start crashed)",
    "later_start_hung": "(stopped when a later start hung)",
    "later_start_out_of_memory": "(stopped when a later start ran out of memory)",
}


def format_duration(median_ns: Decimal) -> str:
    """Format a positive nanosecond duration in readable s, ms, µs, or ns with smooth boundaries."""
    ms = median_ns / _NS_PER_MS
    if ms >= Decimal("999.95"):
        seconds = ms / _MS_PER_S
        quantum = Decimal("0.1") if seconds >= Decimal("9.995") else Decimal("0.01")
        return f"{seconds.quantize(quantum, rounding=ROUND_HALF_UP)} s"
    if ms >= Decimal("9.995"):
        return f"{ms.quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)} ms"
    if ms >= Decimal("0.9995"):
        return f"{ms.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)} ms"
    if ms >= Decimal("0.009995"):
        return f"{ms.quantize(Decimal('0.001'), rounding=ROUND_HALF_UP)} ms"
    if median_ns >= Decimal("999.95"):
        us = median_ns / _NS_PER_US
        return f"{us.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)} µs"
    return f"{median_ns.quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)} ns"


def _budget_span(seconds: int) -> str:
    if seconds % _SECONDS_PER_HOUR == 0:
        return f"{seconds // _SECONDS_PER_HOUR}-hour"
    if seconds % _SECONDS_PER_MINUTE == 0:
        return f"{seconds // _SECONDS_PER_MINUTE}-minute"
    return f"{seconds}-second"


def _partial_stop_text(note: JsonObject) -> str:
    stop_limit = str(note["stop_limit"])
    if stop_limit == "scored_run_budget_seconds":
        seconds = int(str(note["budget_seconds"]))
        return f"{_budget_span(seconds)} scored-run time limit"
    if stop_limit == "point_wall_time_limit_seconds":
        seconds = int(str(note["budget_seconds"]))
        return f"{_budget_span(seconds)} point wall-time limit"
    return _PARTIAL_STOP_TEXT.get(stop_limit, stop_limit.replace("_", " "))


def _partial_stop_clause(note: JsonObject) -> str:
    stop_limit = str(note["stop_limit"])
    later_clause = _LATER_START_STOP_CLAUSES.get(stop_limit)
    if later_clause is not None:
        return later_clause
    return f"(stopped at {_partial_stop_text(note)})"


def format_preview_measurement(values: JsonObject) -> str:
    """Format a preview row's median time, optional range, count, and spread or partial status."""
    median_ns = Decimal(str(values["median"]))
    unit = str(values["unit"])
    unit_label = "per training step" if unit == "ns/training-step" else "per forward pass"
    headline = f"{format_duration(median_ns)} {unit_label}"
    if "minimum" in values and "maximum" in values:
        fastest = format_duration(Decimal(str(values["minimum"])))
        slowest = format_duration(Decimal(str(values["maximum"])))
        headline = f"{headline} (range {fastest} to {slowest})"
    raw_note = values.get("check_note")
    if isinstance(raw_note, dict) and raw_note.get("code") == PARTIAL_ESTIMATE_NOTE:
        completed = int(str(raw_note["completed_intervals"]))
        planned = int(str(raw_note["planned_intervals"]))
        stop_clause = _partial_stop_clause(raw_note)
        return f"{headline} · partial ({completed} of {planned} intervals) {stop_clause}"
    repeats = int(str(values["repeat_count"]))
    structured = any(key in values for key in ("minimum", "start_medians", "labels"))
    if structured:
        unit_word = "interval" if repeats == 1 else "intervals"
    else:
        unit_word = "run" if repeats == 1 else "runs"
    spread = format_percent(
        Decimal(str(values["spread_range_over_median"])),
        threshold=_STEADINESS_THRESHOLD if structured else None,
    )
    return f"{headline} · {repeats} {unit_word}, spread {spread}"


def _format_label_phrase(code: str, note: JsonObject | None, values: JsonObject) -> str:
    if (
        code == LABEL_OUTSIDE_DOUBLING_BAND
        and note is not None
        and note.get("code") == SCALING_OUTSIDE_BAND_NOTE
    ):
        direction = "below band" if note["direction"] == "below_band" else "above band"
        return (
            f"{MEASUREMENT_LABEL_TEXT[code]} ({direction}, ratio {note['ratio']}, "
            f"expected {note['minimum_ratio']} to {note['maximum_ratio']})"
        )
    if code == LABEL_MACHINE_STATE_CHECK_FAILED and "machine_state_failures" in values:
        failures = [
            str(item)
            for item in require_array(values["machine_state_failures"], "machine state failures")
        ]
        detail = format_machine_state_check_causes(failures)
        if detail is not None:
            return f"{MEASUREMENT_LABEL_TEXT[code]} ({detail})"
    if code == LABEL_MEMORY_RUN_FAILED and "memory_run_failure" in values:
        cause = MEMORY_RUN_FAILURE_CAUSES[str(values["memory_run_failure"])]
        return f"{MEASUREMENT_LABEL_TEXT[code]} ({cause})"
    return MEASUREMENT_LABEL_TEXT[code]


def _not_assessable_note_text(values: JsonObject, note: JsonObject) -> str | None:
    code = note["code"]
    if code in {PARTIAL_ESTIMATE_NOTE, SCALING_OUTSIDE_BAND_NOTE}:
        return None
    repeats = int(str(values["repeat_count"]))
    interval_word = "interval" if repeats == 1 else "intervals"
    spread_pct = format_percent(Decimal(str(values["spread_range_over_median"])))
    if code == SCALING_NOT_ASSESSED_NOTE:
        return (
            "doubling check not assessed: one forward exceeds the 10-second target; "
            f"{repeats} {interval_word} within {spread_pct}"
        )
    if code == WARMUP_NOT_ASSESSED_NOTE:
        threshold = int(str(note["warm_threshold_seconds"]))
        discarded = int(str(note["discarded_warm_steps"]))
        step_word = "step" if discarded == 1 else "steps"
        return (
            f"warm-up stability not assessable: one step exceeds {threshold} s; "
            f"timed after {discarded} discarded {step_word}; "
            f"{repeats} {interval_word} within {spread_pct}"
        )
    raise ValueError("unknown public preview check note")


def format_load_to_ready(values: JsonObject) -> str | None:
    """Format observed per-start launch-to-READY durations when present on a public row."""
    raw_loads = values.get("load_to_ready_ns")
    if raw_loads is None:
        return None
    loads = [
        format_duration(Decimal(str(item)))
        for item in require_array(raw_loads, "load to ready durations")
    ]
    prefix = (
        "launch to READY (calibration start): "
        if values.get("load_to_ready_stage") == "calibration"
        else "launch to READY: "
    )
    return prefix + ", ".join(loads)


def format_preview_display(values: JsonObject) -> str:
    """Format the full preview cell: time, range, labels, check notes, and start medians."""
    parts = [f"Preview: {format_preview_measurement(values)}"]
    raw_note = values.get("check_note")
    note = require_object(raw_note, "public check note") if raw_note is not None else None
    raw_labels = values.get("labels")
    if raw_labels is not None:
        codes = [str(item) for item in require_array(raw_labels, "measurement labels")]
        rendered_labels = [
            _format_label_phrase(code, note, values) for code in codes if code != LABEL_PARTIAL
        ]
        if rendered_labels:
            parts.append(", ".join(rendered_labels) + " (unranked)")
        else:
            parts[0] = f"{parts[0]} (unranked)"
    if note is not None:
        note_text = _not_assessable_note_text(values, note)
        if note_text is not None:
            parts.append(note_text)
    raw_starts = values.get("start_medians")
    if raw_starts is not None:
        medians = [
            format_duration(Decimal(str(item)))
            for item in require_array(raw_starts, "start medians")
        ]
        parts.append("start medians: " + ", ".join(medians))
    load_text = format_load_to_ready(values)
    if load_text is not None:
        parts.append(load_text)
    return "; ".join(parts)


def _repeatability_escalation(
    prefix: str, engine: str, device: str, point: str, check: JsonObject
) -> str | None:
    rep = check.get("repeatability")
    if (
        isinstance(rep, dict)
        and rep.get("status") == "mismatched"
        and rep.get("declared_repeatable") is True
    ):
        rep_scope = str(rep.get("scope", ""))
        return f"{prefix}_repeatability_mismatch: {engine} on {device} {point} ({rep_scope})"
    return None


def collect_output_check_escalations(
    rows: Sequence[tuple[str, str, str, str, JsonObject | None]],
) -> tuple[str, ...]:
    """Flag measured forward output-check issues and declared repeatability mismatches."""
    escalations: list[str] = []
    for engine, device, point, status, check in rows:
        if status != "preview" or check is None:
            continue
        scope = check.get("scope")
        if scope == FORWARD_OUTPUT_CHECK_SCOPE:
            outcome = check.get("outcome")
            if outcome in {"failed", "not_checked"}:
                reason = str(check.get("reason_code", ""))
                escalations.append(
                    f"forward_output_check_{outcome}: {engine} on {device} {point} ({reason})"
                )
            rep_note = _repeatability_escalation("forward", engine, device, point, check)
            if rep_note is not None:
                escalations.append(rep_note)
        elif scope == TRAINING_OUTPUT_CHECK_SCOPE:
            rep_note = _repeatability_escalation("training", engine, device, point, check)
            if rep_note is not None:
                escalations.append(rep_note)
    return tuple(escalations)


__all__ = [
    "FRAMING_SENTENCE",
    "JAX_GPU_TRAINING_CACHE_NOTE",
    "OUTPUT_CHECK_NOTE",
    "PYTORCH_COMPARISON_NOTE",
    "RANKING_RULE_NOTE",
    "TRAINING_CONFORMANCE_NOTE",
    "collect_output_check_escalations",
    "format_duration",
    "format_load_to_ready",
    "format_output_check",
    "format_percent",
    "format_preview_display",
    "format_preview_measurement",
]
