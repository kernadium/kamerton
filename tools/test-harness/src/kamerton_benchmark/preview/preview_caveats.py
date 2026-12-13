"""Plain-English time, thread and caveat text for one retained forward-session report.

Every phrase is read from the report itself; no rule is re-applied, so an older report keeps the
status its own harness gave it.
"""

from __future__ import annotations

import re
from decimal import ROUND_HALF_EVEN, Decimal

from ..forward_session.reference.words import (
    NOT_ASSESSED_AGAINST_TOL001,
    format_limit_percent,
    format_percent,
    reference_reason_words,
)
from ..forward_session.scaling_check import ABOVE_BAND, BELOW_BAND, NOT_ASSESSED
from ..jsonio import JsonObject, JsonValue, require_array, require_object, require_string
from ..measurement.measurement_parameters import INFERENCE_UNSUPPORTED_REASON
from ..time_budget.time_budget_core import (
    POINT_WALL_TIME_LIMIT_REASON,
    did_not_finish_within_budget_text,
)

_NANOSECONDS_PER_MILLISECOND = Decimal(1_000_000)
_UNMEASURABLE = "unmeasurable_within_plan_limits"
# Session-point limits that mean the work did not fit the scored-RUN budget.
_TIME_LIMITS = frozenset(
    {"scored_run_budget_seconds", POINT_WALL_TIME_LIMIT_REASON, "calibration_incomplete"}
)
_BUDGET_TEXT_LIMITS = frozenset({"scored_run_budget_seconds", POINT_WALL_TIME_LIMIT_REASON})
# contract: the preview page shows times and spreads to three significant figures.
_SIGNIFICANT_FIGURES = 3
_STOPPED_INTERVALS = re.compile(r"measured_intervals_(\d+)_of_(\d+)\Z")
_STOPPED_SPREAD = re.compile(r"range_over_median_([0-9.]+)\Z")
_CONSUMED_LABELS = re.compile(
    r"(limit_.+|measured_intervals_.+|range_over_median_.+|repeatability_.+|precision_not_satisfied)\Z"
)
_LIMIT_WORDS = {
    "retained_evidence": "the evidence limit",
    "scored_run_budget_seconds": "the scored-run time budget",
    POINT_WALL_TIME_LIMIT_REASON: "the point wall-time limit",
    "load_compile_budget_seconds": "the loading and compilation limit",
    "warm_time_cap": "the warm-up time cap",
    "work_allowance": "the session work allowance",
    "maximum_work_count": "the work-count limit",
}
UNCHECKED_WORDS = "outputs not checked against the reference"
_LABEL_WORDS = {
    "inference_numerics_not_verified": UNCHECKED_WORDS,
    "memory_observation_not_established": "memory use not observed",
    "not_a_measurement": "not a timing run",
    "warmup_unsettled": "warm-up did not settle",
    "warmup_cut_by_time_cap": "warm-up cut by the time cap",
}
_SPEED_WORDS = {
    "precision_or_fitness_or_complete_set_not_satisfied": (
        "time not shown: the report's spread, machine-check or session-count rule was not met"
    ),
    "same_work_repeatability_not_matched": (
        "time not shown: repeat runs were not shown to give identical outputs"
    ),
    "memory_observation_not_established": "time not shown: memory use was not observed",
}
_REPEATABILITY_WORDS = {
    "matched": "repeat runs gave identical outputs",
    "mismatched": "repeat runs gave different outputs",
    "not_assessed": "repeatability not checked",
}


def significant_text(value: Decimal) -> str:
    """Three significant figures in plain decimal form, for example 0.0854, 18.1 or 1230."""
    if value == 0:
        return "0"
    exponent = value.adjusted() - _SIGNIFICANT_FIGURES + 1
    rounded = value.quantize(Decimal(1).scaleb(exponent), rounding=ROUND_HALF_EVEN)
    if rounded.adjusted() > value.adjusted():
        rounded = rounded.quantize(Decimal(1).scaleb(exponent + 1), rounding=ROUND_HALF_EVEN)
    return format(rounded, "f")


def time_text(report: JsonObject) -> str:
    """Milliseconds per forward pass when the report shows a time; otherwise 'not shown'."""
    speed = require_object(report["inference_speed"], "inference speed")
    if speed["status"] != "observed":
        return "not shown"
    nanoseconds = Decimal(require_string(speed["median_ns"], "median time"))
    return significant_text(nanoseconds / _NANOSECONDS_PER_MILLISECOND)


def batch_time_text(report: JsonObject, batch_size: int) -> str:
    """A large-batch time: the batch, milliseconds per batch and examples per second."""
    speed = require_object(report["inference_speed"], "inference speed")
    if speed["status"] != "observed":
        return report_status(report) or "not shown"
    nanoseconds = Decimal(require_string(speed["median_ns"], "median time"))
    per_second = Decimal(batch_size) * Decimal(1_000_000_000) / nanoseconds
    return (
        f"batch {batch_size}: {significant_text(nanoseconds / _NANOSECONDS_PER_MILLISECOND)} ms, "
        f"{significant_text(per_second)} examples/s"
    )


def report_status(report: JsonObject) -> str | None:
    """Why a retained report shows no time, when the cause has a short name."""
    if INFERENCE_UNSUPPORTED_REASON in require_string(report["reason"], "report reason").split(
        "; "
    ):
        return "unsupported"
    session = report.get("forward_session")
    if (
        not isinstance(session, dict)
        or session.get("outcome") != _UNMEASURABLE
        or session.get("limit_reason") not in _TIME_LIMITS
    ):
        return None
    fastest = _fastest_forward_ns(session)
    if fastest is None:
        return "stopped within plan limits (no completed interval)"
    milliseconds = significant_text(fastest / _NANOSECONDS_PER_MILLISECOND)
    return f"stopped within plan limits (fastest completed forward {milliseconds} ms)"


def _fastest_forward_ns(session: JsonObject) -> Decimal | None:
    """The fastest per-forward time of any completed run in the session records."""
    intervals = session.get("intervals")
    observations = [session.get("calibration"), *(intervals if isinstance(intervals, list) else [])]
    rates = [
        Decimal(str(run["duration_ns"])) / Decimal(str(run["work_count"]))
        for observation in observations
        if isinstance(observation, dict)
        for run in _session_runs(observation)
        if int(str(run["work_count"])) > 0
    ]
    return min(rates) if rates else None


def _session_runs(observation: JsonObject) -> list[JsonObject]:
    sample = observation.get("sample")
    record = sample.get("session_time_budget") if isinstance(sample, dict) else None
    runs = record.get("runs") if isinstance(record, dict) else None
    return [run for run in runs if isinstance(run, dict)] if isinstance(runs, list) else []


def threads_text(report: JsonObject) -> str:
    """The median threads used over the measured runs, from engine_thread_use when recorded."""
    threads = report.get("engine_thread_use")
    if threads is None:
        return "not recorded"
    median = require_object(threads, "thread use").get("median_threads_used")
    return "incomplete" if median is None else require_string(median, "threads used")


def report_caveats(report: JsonObject) -> list[str]:
    """Each unqualified reason in plain English, beside the number it qualifies."""
    labels = require_string(report["reason"], "report reason").split("; ")
    caveats: list[str] = []
    speed = require_object(report["inference_speed"], "inference speed")
    if speed["status"] != "observed":
        reason = str(speed.get("reason"))
        caveats.append(_SPEED_WORDS.get(reason, "time not shown: " + _words(reason)))
    caveats.extend(_label_caveats(report, labels))
    caveats.extend(_toolchain_caveats(report))
    caveats.extend(_spread_caveats(report, labels))
    caveats.extend(_warm_up_caveats(report))
    repeatability = report.get("repeatability")
    if repeatability is not None:
        status = str(require_object(repeatability, "repeatability")["status"])
        caveats.append(_REPEATABILITY_WORDS.get(status, "repeatability " + _words(status)))
    return list(dict.fromkeys(caveats))


def _unmeasurable_budget_caveat(report: JsonObject, labels: list[str]) -> str:
    session = report.get("forward_session")
    parameters = report.get("measurement_parameters")
    budget = parameters.get("session_time_budget") if isinstance(parameters, dict) else None
    limit = session.get("limit_reason") if isinstance(session, dict) else None
    if isinstance(budget, dict) and isinstance(limit, str) and limit in _BUDGET_TEXT_LIMITS:
        seconds = budget.get(limit)
        if type(seconds) is int and seconds >= 1:
            return did_not_finish_within_budget_text(seconds)
    return "not measurable within the plan's limits" + _stopped_at(report, labels)


def _label_caveats(report: JsonObject, labels: list[str]) -> list[str]:
    caveats: list[str] = []
    for label in labels:
        if _CONSUMED_LABELS.match(label):
            continue
        if label == "scored_outside_plan_limits":
            caveats.append(_stopped_set(report, labels))
        elif label == "unmeasurable_within_plan_limits":
            caveats.append(_unmeasurable_budget_caveat(report, labels))
        elif label.startswith("fitness_check_changed_"):
            caveats.append(
                "machine check changed: " + _words(label.removeprefix("fitness_check_changed_"))
            )
        elif label.startswith("fitness_"):
            caveats.append("machine check failed: " + _words(label.removeprefix("fitness_")))
        elif label in _SCALING_WORDS:
            caveats.append(_scaling_caveat(report, label))
        else:
            caveats.append(_LABEL_WORDS.get(label, _words(label)))
    return caveats


# Julia Reactant's ROCm route turns XLA autotuning off (level 0) only on a chip the
# prebuilt library has no code for; its producer toolchain records the level and the reason
# (src/julia/Kamerton/ext/runtime/reactant_target_observation.jl).
_AUTOTUNE_LEVEL = "xla_gpu_autotune_level"
_AUTOTUNE_REASON = "xla_gpu_autotune_reason"
_AUTOTUNE_REASON_WORDS = {
    "chip_not_supported_by_reactant_prebuilt_library": (
        "Reactant's prebuilt library does not support this chip"
    ),
}


def _toolchain_caveats(report: JsonObject) -> list[str]:
    """'XLA tuning off: ...' when the producer toolchain records autotune level 0."""
    recorded = _producer_toolchain(report)
    if recorded.get(_AUTOTUNE_LEVEL) != "0":
        return []
    reason = recorded.get(_AUTOTUNE_REASON, "reason not recorded")
    return ["XLA tuning off: " + _AUTOTUNE_REASON_WORDS.get(reason, _words(reason))]


def _producer_toolchain(report: JsonObject) -> dict[str, str]:
    """The result's producer toolchain rows by name; empty when the report has none."""
    value: JsonValue = report.get("route_identity")
    for name in ("build_configuration", "runtime_identity", "producer", "toolchain"):
        value = value.get(name) if isinstance(value, dict) else None
    rows = value if isinstance(value, list) else []
    return {
        str(row["name"]): str(row["version"])
        for row in rows
        if isinstance(row, dict) and "name" in row and "version" in row
    }


# The scaling guard rail marks a row and never withholds its time.
_SCALING_WORDS = {
    BELOW_BAND: "the time does not grow with the work",
    ABOVE_BAND: "the engine slows down as the work grows",
    NOT_ASSESSED: "scaling not checked: no doubled calibration run",
}


def _scaling_caveat(report: JsonObject, label: str) -> str:
    """The scaling label in words, with the measured ratio and its band when there is one."""
    check = require_object(report["scaling_check"], "scaling check")
    if check["ratio"] is None:
        return _SCALING_WORDS[label]
    band = require_object(check["band"], "scaling band")
    return (
        f"{_SCALING_WORDS[label]} (twice the forward passes took {check['ratio']} times as long; "
        f"band {band['minimum_ratio']} to {band['maximum_ratio']})"
    )


def _spread_caveats(report: JsonObject, labels: list[str]) -> list[str]:
    """Interval-to-interval spread: against the rule for a full set; omitted on partial sets."""
    precision = report.get("precision")
    if isinstance(precision, dict) and precision["satisfies_precision_rule"] is False:
        rule = require_object(precision["rule"], "precision rule")
        limit = Decimal(str(rule["maximum_ratio"]))
        spread = format_percent(Decimal(str(precision["range_over_median"])), threshold=limit)
        return [f"intervals varied {spread} (limit {format_limit_percent(limit)})"]
    stopped = [match for label in labels if (match := _STOPPED_SPREAD.match(label))]
    if stopped:
        return [f"intervals varied {format_percent(Decimal(stopped[0].group(1)))}"]
    if "precision_not_satisfied" in labels:
        return ["too few intervals to judge the spread"]
    return []


def _stopped_set(report: JsonObject, labels: list[str]) -> str:
    """'partial estimate, 5 of 9 intervals (stopped at ...)' from the labels, else the record."""
    counted = [match for label in labels if (match := _STOPPED_INTERVALS.match(label))]
    if counted:
        measured, planned = counted[0].group(1), counted[0].group(2)
    else:
        estimates = require_array(report["interval_estimates_ns_per_forward"], "estimates")
        parameters = require_object(report["measurement_parameters"], "parameters")
        sampling = require_object(parameters["sampling"], "sampling")
        measured, planned = str(len(estimates)), str(sampling["interval_count"])
    return f"partial estimate, {measured} of {planned} intervals" + _stopped_at(report, labels)


def _stopped_at(report: JsonObject, labels: list[str]) -> str:
    limits = [label.removeprefix("limit_") for label in labels if label.startswith("limit_")]
    session = require_object(report["forward_session"], "forward session")
    limit = limits[0] if limits else session.get("limit_reason")
    if limit is None:
        return ""
    return f" (stopped at {_LIMIT_WORDS.get(str(limit), _words(str(limit)) + ' limit')})"


def _warm_up_caveats(report: JsonObject) -> list[str]:
    caveats: list[str] = []
    unstable = report.get("warm_not_stable_sessions")
    if isinstance(unstable, int) and unstable > 0:
        caveats.append(f"{_sessions(unstable)} did not settle during warm-up")
    slowed: JsonValue = report.get("warm_slowdown_sessions")
    if isinstance(slowed, list) and slowed:
        caveats.append(f"{_sessions(len(slowed))} slowed down during warm-up")
    return caveats


def _sessions(count: int) -> str:
    return "1 session" if count == 1 else f"{count} sessions"


def reference_text(record: JsonObject | None) -> str:
    """The retained reference check in plain words, always with how many values it compared."""
    if record is None:
        return UNCHECKED_WORDS + " (0 values compared)"
    count = int(str(record["compared_value_count"]))
    compared = f" ({count} value{'' if count == 1 else 's'} compared{_rows_text(record)})"
    rows = [
        require_object(require_object(row, "comparison")["differences"], "differences")
        for row in require_array(record["comparisons"], "comparisons")
    ]
    if not rows:
        error = record.get("error")
        reason = (
            f"the check failed ({require_object(error, 'error')['code']})"
            if error is not None
            else reference_reason_words(str(record["reason"]))
        )
        return "not checked against the reference: " + reason + compared
    if record["outcome"] == "within_tolerance":
        if record.get("reason") == NOT_ASSESSED_AGAINST_TOL001:
            return (
                "matches the reference within the 10% line "
                "(not assessed against TOL-001)" + compared
            )
        return "matches the reference within tolerance" + compared
    largest = max(Decimal(repr(float(str(row["maximum_absolute_difference"])))) for row in rows)
    steps = max(int(str(row["maximum_ulp_distance"])) for row in rows)
    text = (
        "matches the reference exactly"
        if steps == 0
        else f"differs from the reference by up to {significant_text(largest)} "
        f"({steps} {'step' if steps == 1 else 'steps'} of the stored type)"
    )
    if record["outcome"] == "outside_tolerance":
        raw_reason = record.get("reason")
        failure_words = (
            reference_reason_words(str(raw_reason))
            if isinstance(raw_reason, str)
            else "outside TOL-001 tolerance"
        )
        return f"{text}, {failure_words}{compared}"
    return text + compared + "; no tolerance: " + reference_reason_words(str(record["reason"]))


def _rows_text(record: JsonObject) -> str:
    """Above batch 1: every row was checked against its own distinct example's answer."""
    rows = record.get("rows")
    if not isinstance(rows, dict):
        return ""
    examples = rows["distinct_example_count"]
    return f"; every row checked, row r against example r mod {examples} of {examples} distinct"


def agreement_text(agreement: JsonObject | None, route_id: str) -> str | None:
    """How far this route's outputs are from the median of all engines on the same inputs."""
    if agreement is None:
        return None
    distance = require_object(agreement["from_median"], "distances").get(route_id)
    if distance is None:
        return None
    engines = f"the median of {agreement['engine_count']} engines"
    largest = Decimal(repr(float(str(distance))))
    text = (
        f"same as {engines}"
        if largest == 0
        else f"up to {significant_text(largest)} from {engines}"
    )
    if agreement["reference_suspect"] is True:
        text += "; reference suspect: most engines agree with each other but not with the reference"
    return text


def suspect_line(label: str, agreement: JsonObject) -> str:
    return (
        f"- {label}: reference suspect: {agreement['closer_engine_count']} of "
        f"{agreement['engine_count']} engines agree with each other more closely than with the "
        "reference, so its verdicts there need checking."
    )


def _words(label: str) -> str:
    return label.replace("_", " ")
