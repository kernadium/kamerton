"""Elapsed/completed-forward estimates without qualification promotion."""

from decimal import Decimal
from pathlib import Path

from ..jsonio import JsonObject, JsonValue, require_array, require_integer, require_object
from ..machine.interval_telemetry import summarize_environment_telemetry
from ..machine.machine_identity import require_report_run_identity
from ..machine.measurement_fitness import (
    assess_environment,
    assess_fitness,
    changed_fitness_failures,
    fitness_failures_allow_keeping_time,
    mains_checked,
)
from ..machine.measurement_memory import (
    apply_memory_projection,
    memory_run_failure_code,
    observer_qualification_failures,
)
from ..measurement.measurement_parameters import (
    energy_required_for_speed,
    fitness_overrides,
    precision_observation,
    records_only,
    validate_measurement_parameters,
)
from ..publication.wall_observation import session_load_report
from ..runtime.route_inputs import route_report_identity
from ..statistics import decimal_text, median_decimal
from ..time_budget.duration_schedule import (
    DurationReportSpec,
    apply_equal_start_median,
    collect_session_duration_extensions,
    session_interval_durations_ns,
)
from ..time_budget.time_budget_core import (
    POINT_WALL_TIME_LIMIT_REASON,
    collect_warmup_failure_reasons,
    did_not_finish_within_budget_text,
)
from .parameters import (
    SESSION_BASIS,
    session_observations,
    session_settings,
    timed_forward_observations,
)
from .scaling_check import apply_scaling_check
from .thread_use import report_thread_use
from .time_budget import (
    SESSION_FORWARD_SAFETY_BOUND,
    TimeBudget,
    is_time_budget,
    time_budget_summary,
)

# Complete benchmark points retain their measurements; unstable warm-ups or wide spread stay
# unranked with explicit reason labels rather than withholding the time.
_TIMED_OUTCOMES = frozenset({"scored", "scored_unqualified"})
_PLAN_LIMIT_OUTCOME = "scored_outside_plan_limits"


def _timed(record: JsonObject) -> bool:
    session = require_object(
        require_object(record["sample"], "sample")["session_time_budget"], "session record"
    )
    return session["measured_duration_ns"] is not None


def interval_estimate(record: JsonObject) -> Decimal:
    session = require_object(
        require_object(record["sample"], "sample")["session_time_budget"], "session record"
    )
    count = require_integer(
        session["measured_work_count"],
        1,
        SESSION_FORWARD_SAFETY_BOUND,
        "completed forwards",
    )
    duration = require_integer(
        require_object(record["sample"], "sample")["duration_ns"],
        1,
        (1 << 63) - 1,
        "external interval duration",
    )
    return Decimal(duration) / Decimal(count)


def interval_fitness(
    raw: JsonObject, parameters: JsonObject
) -> tuple[list[JsonValue], list[str], bool]:
    """Join point admission, every interval boundary and in-window power observations."""
    metadata = require_object(raw["forward_session"], "forward session")
    failures: list[str] = []
    fitness: list[JsonValue] = []
    environment_failures: list[str] = []
    if raw["report_kind"] == "benchmark":
        thresholds = require_object(parameters["fitness"], "fitness")
        start = require_object(raw["session_start"], "session start")
        fitness.append(assess_fitness(start, start, thresholds))
        for value in session_observations(metadata):
            record = require_object(value, "interval")
            environment = require_object(record["sample"], "sample").get("environment_diagnostics")
            environment_failures.extend(
                assess_environment(
                    require_object(environment, "environment") if environment is not None else None,
                    thresholds["power_profile"],
                    mains_checked=mains_checked(thresholds),
                )
            )
            fitness.append(
                assess_fitness(
                    require_object(record["before"], "before"),
                    require_object(record["after"], "after"),
                    thresholds,
                    check_start=False,
                )
            )
        for value in fitness:
            failures.extend(
                "fitness_" + str(code)
                for code in require_array(
                    require_object(value, "fitness")["complaint_codes"], "complaints"
                )
            )
        failures.extend("fitness_" + code for code in environment_failures)
        failures.extend(changed_fitness_failures(thresholds))
    fit = (
        not environment_failures
        and not fitness_overrides(require_object(parameters["fitness"], "fitness"))
        and all(
            require_object(value, "fitness")["assessable"] is True
            and require_object(value, "fitness")["satisfies_explicit_unselected_thresholds"] is True
            for value in fitness
        )
    )
    return fitness, failures, fit


def _warmup_disclosure(parameters: JsonObject) -> JsonObject:
    settings = session_settings(parameters)
    sampling = require_object(parameters["sampling"], "interval sampling")
    return {
        "policy": "session_time_budget",
        "round_target_ns": settings["warm_round_target_ns"],
        "minimum_ns": settings["warm_minimum_ns"],
        "maximum_ns": settings["warm_maximum_ns"],
        "min_warm_rounds": settings["min_warm_rounds"],
        "warm_time_cap_seconds": settings["warm_time_cap_seconds"],
        "stable_last": sampling["stable_last"],
        "maximum_ratio": sampling["stable_ratio_max"],
        "slowdown_ratio_max": settings["slowdown_ratio_max"],
    }


def _scope_disclosure(parameters: JsonObject) -> JsonObject:
    """Keep the fixed timing boundary and actual declared warm work readable together."""
    return {
        "preparation_scope": (
            "worker_session_preparation_before_child_launch_through_READY_"
            "including_startup_authentication_loading_and_compilation"
        ),
        "timing_includes": (
            "one_RUN_transfer_repeated_completed_ordinary_forwards_and_"
            "completed_ACK_with_existing_bookkeeping_and_supervision"
        ),
        "timing_excludes": (
            "preparation_warmup_FINISH_publication_artifact_consumption_and_trace_writing"
        ),
        "warmup": _warmup_disclosure(parameters),
        "final_output_loss_scope": (
            "after_FINISH_actual_final_cumulative_forward_including_warm_work"
        ),
        "permanent_engine_property": False,
    }


def _spread_beyond_rule(precision: JsonObject | None) -> bool:
    """Complete positive intervals whose range over median exceeds the spread rule."""
    return (
        precision is not None
        and precision["satisfies_precision_rule"] is False
        and precision["all_estimates_positive"] is True
    )


def _spread_reason(precision: JsonObject) -> str:
    rule = require_object(precision["rule"], "precision rule")
    return (
        f"range_over_median_{precision['range_over_median']}"
        f"_above_maximum_ratio_{rule['maximum_ratio']}"
    )


def _partial_set_labels(
    metadata: JsonObject, estimates: list[Decimal], planned_intervals: int
) -> list[str]:
    """Labels for a partial estimate stopped before all planned intervals finished."""
    if (
        metadata["outcome"] != _PLAN_LIMIT_OUTCOME
        or not estimates
        or any(value <= 0 for value in estimates)
    ):
        return []
    labels = [_PLAN_LIMIT_OUTCOME]
    limit_reason = metadata.get("limit_reason")
    if limit_reason is not None:
        labels.append(f"limit_{limit_reason}")
    labels.append(f"measured_intervals_{len(estimates)}_of_{planned_intervals}")
    return labels


def _inference_speed(
    estimates: list[Decimal],
    metadata: JsonObject,
    budget: TimeBudget,
    *,
    observed: bool,
) -> JsonObject:
    if observed:
        ordered = sorted(estimates)
        return {
            "status": "observed",
            "median_ns": decimal_text(median_decimal(ordered)),
            "minimum_ns": decimal_text(ordered[0]),
            "maximum_ns": decimal_text(ordered[-1]),
        }
    if metadata.get("limit_reason") == "scored_run_budget_seconds":
        return {
            "status": "not_measured",
            "reason": did_not_finish_within_budget_text(budget.scored_run_budget_seconds),
        }
    if metadata.get("limit_reason") == POINT_WALL_TIME_LIMIT_REASON:
        return {
            "status": "not_measured",
            "reason": did_not_finish_within_budget_text(budget.point_wall_time_limit_seconds),
        }
    return {
        "status": "not_measured",
        "reason": "precision_or_fitness_or_complete_set_not_satisfied",
    }


def _warmup_failure_reasons(metadata: JsonObject, *, require_fallback: bool = True) -> list[str]:
    records = [
        require_object(
            require_object(require_object(item, "observation")["sample"], "sample")[
                "session_time_budget"
            ],
            "session record",
        )
        for item in session_observations(metadata)
    ]
    return collect_warmup_failure_reasons(records, require_fallback=require_fallback)


def _session_speed(
    raw: JsonObject, estimates: list[Decimal]
) -> tuple[JsonObject | None, list[JsonValue], JsonObject, list[str]]:
    """Precision record, fitness records, shown speed and report reasons of one session point."""
    parameters = require_object(raw["measurement_parameters"], "parameters")
    budget = TimeBudget.from_parameters(parameters)
    metadata = require_object(raw["forward_session"], "forward session")
    rule = require_object(parameters["precision"], "precision")
    measured = raw["report_kind"] == "benchmark"
    complete = (
        measured
        and metadata["outcome"] in _TIMED_OUTCOMES
        and len(estimates) == budget.interval_count
    )
    precision = precision_observation(estimates, rule) if complete else None
    failures = ["inference_numerics_not_verified"]
    fitness, fitness_failures, fit = interval_fitness(raw, parameters)
    failures.extend(fitness_failures)
    if not measured:
        failures.append("not_a_measurement")
    accepted_precision = precision is not None and precision["satisfies_precision_rule"] is True
    spread_beyond_rule = _spread_beyond_rule(precision)
    if complete and not accepted_precision:
        failures.append("precision_not_satisfied")
    if spread_beyond_rule:
        failures.append(_spread_reason(require_object(precision, "precision")))
    if measured and (not complete or metadata["outcome"] != "scored"):
        failures.append(str(metadata["outcome"]))
    if measured and metadata["outcome"] in {"scored_unqualified", _PLAN_LIMIT_OUTCOME}:
        failures.extend(
            _warmup_failure_reasons(
                metadata, require_fallback=metadata["outcome"] == "scored_unqualified"
            )
        )
    keep_time_fit = fitness_failures_allow_keeping_time(
        fitness_failures,
        fit=fit,
        has_overrides=bool(fitness_overrides(require_object(parameters["fitness"], "fitness"))),
    )
    partial_labels = (
        _partial_set_labels(metadata, estimates, budget.interval_count) if keep_time_fit else []
    )
    failures.extend(partial_labels)
    publishable = complete or metadata["outcome"] == _PLAN_LIMIT_OUTCOME
    observed = (
        measured
        and keep_time_fit
        and publishable
        and bool(estimates)
        and all(value > 0 for value in estimates)
    )
    return (
        precision,
        fitness,
        _inference_speed(estimates, metadata, budget, observed=observed),
        failures,
    )


def _start_interval_estimates(record: JsonObject) -> list[Decimal]:
    sample = require_object(record["sample"], "sample")
    session = require_object(sample["session_time_budget"], "session record")
    durations = session_interval_durations_ns(session)
    if not durations:
        return []
    count = require_integer(
        session["measured_work_count"],
        1,
        SESSION_FORWARD_SAFETY_BOUND,
        "completed forwards",
    )
    if len(durations) == 1 and "measured_intervals_ns" not in session:
        external = require_integer(
            sample["duration_ns"],
            1,
            (1 << 63) - 1,
            "external interval duration",
        )
        return [Decimal(external) / Decimal(count)]
    return [Decimal(duration) / Decimal(count) for duration in durations]


def _forward_duration_extensions(
    parameters: JsonObject,
    metadata: JsonObject,
    intervals: list[JsonValue],
    start_estimates: list[list[Decimal]],
) -> JsonObject:
    if not is_time_budget(parameters):
        return {}
    budget = TimeBudget.from_parameters(parameters)
    limit = metadata.get("limit_reason")
    spec = DurationReportSpec(
        schedule=budget.start_schedule,
        limit_reason=None if limit is None else str(limit),
    )
    return collect_session_duration_extensions(spec, intervals, start_estimates)


def _interval_telemetry(intervals: list[JsonValue]) -> JsonObject:
    environments = [
        require_object(env, "environment") if isinstance(env, dict) else None
        for item in intervals
        for env in (
            require_object(require_object(item, "interval")["sample"], "sample").get(
                "environment_diagnostics"
            ),
        )
    ]
    return {"interval_telemetry": summarize_environment_telemetry(environments)}


def derive_session_report(
    raw: JsonObject, schema: str, identity_fields: tuple[str, ...]
) -> JsonObject:
    parameters = require_object(raw["measurement_parameters"], "parameters")
    metadata = require_object(raw["forward_session"], "forward session")
    binding = require_object(raw["binding"], "binding")
    measured = raw["report_kind"] == "benchmark"
    intervals = timed_forward_observations(metadata)
    # A session stopped by a limit before its measured RUN keeps its warm prefix but has no
    # interval to estimate; the prefix stays in retained observations, outside scored timing.
    start_estimates = [
        _start_interval_estimates(require_object(value, "interval")) for value in intervals
    ]
    estimates = [estimate for group in start_estimates for estimate in group]
    precision, fitness, speed, failures = _session_speed(raw, estimates)
    extensions = (
        _forward_duration_extensions(parameters, metadata, intervals, start_estimates)
        if measured
        else {}
    )
    speed = apply_equal_start_median(speed, extensions)
    scaling = apply_scaling_check(metadata, failures) if measured else {}
    return {
        **{field: raw[field] for field in identity_fields},
        "schema": schema,
        "report_kind": raw["report_kind"],
        "requested_execution": raw["requested_execution"],
        "orchestration_status": "completed",
        "measurement_claim": "none",
        "qualification": "unqualified",
        "qualification_artifact_binding": "verified_existing_route_records"
        if binding["prior_accepted_route_evidence_bound"] is True
        else "bytes_only_not_semantic_acceptance",
        "publication_eligible": False,
        "reason": "; ".join(dict.fromkeys(failures)),
        "measurement_basis": SESSION_BASIS,
        "measurement_parameters": parameters,
        "timing_scope": raw["timing_scope"],
        "route_identity": route_report_identity(binding),
        "prior_accepted_route_evidence_bound": binding["prior_accepted_route_evidence_bound"],
        "measured_workload_evidence_bound": False,
        "inference_numerics_label": "inference numerics not verified for this diagnostic shape",
        "inference_speed_scope": "warmed_ordinary_session_completed_work_diagnostic",
        "inference_speed": speed,
        "steady_state_inference_speed": False,
        "inference_energy": {"status": "not_measured", "reason": "implementation_missing"},
        "estimator": "external_elapsed_ns_divided_by_acknowledged_completed_forwards",
        "interval_estimates_ns_per_forward": [decimal_text(value) for value in estimates],
        "precision": precision,
        "fitness": fitness,
        "scored_observations": intervals,
        "forward_session": metadata,
        "comparisons": [],
        "ipc_diagnostics": raw["ipc_diagnostics"],
        "ipc_subtracted": False,
        "baseline_usage": "diagnostic_only_no_accepted_route_baseline",
        **_scope_disclosure(parameters),
        **_startup_observations(raw),
        **(time_budget_summary(metadata) if is_time_budget(parameters) and measured else {}),
        **extensions,
        **(_interval_telemetry(intervals) if measured else {}),
        **scaling,
        **(_thread_use(intervals) if measured else {}),
        **(require_report_run_identity(raw) if measured else {}),
    }


def _thread_use(intervals: list[JsonValue]) -> JsonObject:
    """Threads used per timed interval, beside the speed; absent when threads were not recorded."""
    samples = [
        require_object(require_object(value, "interval")["sample"], "sample")
        for value in intervals
        if _timed(require_object(value, "interval"))
    ]
    observation = report_thread_use(samples)
    return {} if observation is None else {"engine_thread_use": observation}


def _startup_observations(raw: JsonObject) -> JsonObject:
    """Project completed sessions alongside the preparation observation."""
    metadata = require_object(raw["forward_session"], "forward session")
    samples = [
        require_object(require_object(value, "record")["sample"], "sample")
        for value in (session_observations(metadata) if "intervals" in metadata else [])
    ]
    return {
        "preparation_to_ready": [sample["preparation_to_ready"] for sample in samples],
        **session_load_report(
            [
                *samples,
                *require_array(raw.get("correctness_samples", []), "correctness samples"),
            ]
        ),
    }


def derive_forward_session_report(
    raw: JsonObject, schema: str, identity_fields: tuple[str, ...], *, policy_root: Path | None
) -> JsonObject:
    parameters = validate_measurement_parameters(raw["measurement_parameters"])
    kind = raw["report_kind"]
    if kind == "build":
        return build_session_report(raw, schema, identity_fields)
    report = derive_session_report(raw, schema, identity_fields)
    failures = (
        (
            observer_qualification_failures(
                raw, energy_required=energy_required_for_speed(raw, policy_root)
            )
            if records_only(parameters)
            else ["memory_observation_not_established"]
        )
        if kind == "benchmark"
        else []
    )
    if failures:
        report["qualification"] = "unqualified"
        report["reason"] = str(report["reason"]) + "; " + "; ".join(failures)
        if failures != ["untimed_memory_run_failed"] or memory_run_failure_code(raw) is None:
            report["inference_speed"] = {
                "status": "not_measured",
                "reason": "memory_observation_not_established",
            }
    apply_memory_projection(report, raw)
    return report


def build_session_report(
    raw: JsonObject, schema: str, identity_fields: tuple[str, ...]
) -> JsonObject:
    """A build receipt reports no engine execution, residency observation or timed interval."""
    binding = require_object(raw["binding"], "binding")
    return {
        **{field: raw[field] for field in identity_fields},
        "schema": schema,
        "report_kind": "build",
        "requested_execution": raw["requested_execution"],
        "orchestration_status": "completed",
        "measurement_claim": "none",
        "qualification": "unqualified",
        "qualification_artifact_binding": "verified_existing_route_records"
        if binding["prior_accepted_route_evidence_bound"] is True
        else "bytes_only_not_semantic_acceptance",
        "publication_eligible": False,
        "reason": "build_only_no_engine_execution",
        "measurement_basis": SESSION_BASIS,
        "measurement_parameters": raw["measurement_parameters"],
        "route_identity": route_report_identity(binding),
        "timing_scope": "not_measured",
        "inference_speed": {"status": "not_measured", "reason": "build_only_no_engine_execution"},
        "inference_energy": {"status": "not_measured", "reason": "implementation_missing"},
        "baseline_usage": "not_measured",
    }
