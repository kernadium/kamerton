"""Report derivation for ordinary_train_session_completed_work_v1 cell reports."""

from __future__ import annotations

from decimal import Decimal

from ..comparison.trained_weights import TRAINED_WEIGHTS_LABEL, comparison_training_engine
from ..forward_session.thread_use import report_thread_use
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_integer,
    require_object,
)
from ..machine.interval_telemetry import summarize_environment_telemetry
from ..machine.machine_identity import require_report_run_identity
from ..machine.measurement_fitness import (
    assess_environment,
    assess_fitness,
    changed_fitness_failures,
    fitness_failures_allow_keeping_time,
    mains_checked,
)
from ..machine.steady_step_memory import aggregate_session_memory
from ..measurement.measurement_parameters import fitness_overrides, precision_observation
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
)
from .parameters import (
    STEP_SAFETY_LIMIT_REASON,
    TRAIN_ESTIMATOR,
    TRAIN_SESSION_BASIS,
    TRAIN_SESSION_SAFETY_BOUND,
    TRAIN_SPEED_SCOPE,
    TrainTimeBudget,
    did_not_finish_within_budget_text,
    train_session_observations,
    validate_train_session_parameters,
)
from .session import is_gpu_execution

_TIMED_OUTCOMES = frozenset({"scored", "scored_unqualified"})
_OUTSIDE_LIMITS_OUTCOME = "scored_outside_plan_limits"


def _timed_interval(record: JsonObject) -> bool:
    session = require_object(record["sample"], "sample")["session_time_budget"]
    return type(require_object(session, "session record")["measured_duration_ns"]) is int


def train_interval_estimate(record: JsonObject) -> Decimal:
    """Compute elapsed_ns / N directly from the completed-work interval."""
    sample = require_object(record["sample"], "sample")
    session = require_object(sample["session_time_budget"], "session record")
    count = require_integer(
        session["measured_work_count"], 1, TRAIN_SESSION_SAFETY_BOUND, "completed steps"
    )
    duration = require_integer(
        session["measured_duration_ns"], 1, (1 << 63) - 1, "measured duration"
    )
    return Decimal(duration) / Decimal(count)


def _train_fitness(
    raw: JsonObject, parameters: JsonObject
) -> tuple[list[JsonValue], list[str], bool]:
    metadata = require_object(raw["train_session"], "train_session")
    failures: list[str] = []
    fitness: list[JsonValue] = []
    env_failures: list[str] = []
    if raw["report_kind"] == "benchmark":
        thresholds = require_object(parameters["fitness"], "fitness")
        start = require_object(raw.get("session_start"), "pre-preparation session fitness")
        fitness.append(assess_fitness(start, start, thresholds))
        for item in train_session_observations(metadata):
            record = require_object(item, "session observation")
            env = require_object(record["sample"], "sample").get("environment_diagnostics")
            env_failures.extend(
                assess_environment(
                    require_object(env, "environment") if env is not None else None,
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
        for item in fitness:
            failures.extend(
                "fitness_" + str(code)
                for code in require_array(
                    require_object(item, "fitness")["complaint_codes"], "codes"
                )
            )
        failures.extend("fitness_" + code for code in env_failures)
        failures.extend(changed_fitness_failures(thresholds))
    fit = (
        not env_failures
        and not fitness_overrides(require_object(parameters["fitness"], "fitness"))
        and all(
            require_object(item, "fitness")["assessable"] is True
            and require_object(item, "fitness")["satisfies_explicit_unselected_thresholds"] is True
            for item in fitness
        )
    )
    return fitness, failures, fit


def _spread_beyond_rule(precision: JsonObject | None) -> bool:
    return (
        precision is not None
        and precision["satisfies_precision_rule"] is False
        and precision["all_estimates_positive"] is True
    )


def _partial_set_labels(
    metadata: JsonObject, estimates: list[Decimal], planned_intervals: int
) -> list[str]:
    if (
        metadata["outcome"] != _OUTSIDE_LIMITS_OUTCOME
        or not estimates
        or any(value <= 0 for value in estimates)
    ):
        return []
    reasons = [_OUTSIDE_LIMITS_OUTCOME]
    if metadata.get("limit_reason") is not None:
        reasons.append(f"limit_{metadata['limit_reason']}")
    reasons.append(f"measured_intervals_{len(estimates)}_of_{planned_intervals}")
    return reasons


def _correctness_records_bound(binding: JsonObject) -> bool:
    return (
        binding.get("prior_accepted_route_evidence_bound") is True
        and binding.get("measured_workload_evidence_bound") is True
    )


def _warmup_records(metadata: JsonObject) -> tuple[JsonObject | None, list[JsonObject]]:
    cal = metadata.get("calibration")
    cal_rec = (
        require_object(
            require_object(cal["sample"], "calibration sample")["session_time_budget"],
            "calibration record",
        )
        if isinstance(cal, dict)
        else None
    )
    intervals = [
        require_object(
            require_object(require_object(item, "interval")["sample"], "sample")[
                "session_time_budget"
            ],
            "session record",
        )
        for item in require_array(metadata["intervals"], "intervals")
    ]
    return cal_rec, intervals


def _warmup_failure_reasons(metadata: JsonObject) -> list[str]:
    cal_rec, intervals = _warmup_records(metadata)
    if cal_rec is None:
        return ["warmup_unsettled"]
    return collect_warmup_failure_reasons([cal_rec, *intervals])


def _append_limit_and_outcome_failures(
    failures: list[str],
    metadata: JsonObject,
    budget: TrainTimeBudget,
    *,
    measured: bool,
    complete: bool,
) -> None:
    if measured and (not complete or metadata["outcome"] != "scored"):
        failures.append(str(metadata["outcome"]))
    if measured and (complete or metadata["outcome"] == _OUTSIDE_LIMITS_OUTCOME):
        failures.extend(_warmup_failure_reasons(metadata))
    if metadata.get("limit_reason") == "step_safety_limit":
        failures.append(STEP_SAFETY_LIMIT_REASON)
    if (
        metadata.get("limit_reason") == "scored_run_budget_seconds"
        and metadata.get("outcome") == "unmeasurable_within_plan_limits"
    ):
        failures.append(did_not_finish_within_budget_text(budget.scored_run_budget_seconds))
    elif (
        metadata.get("limit_reason") == POINT_WALL_TIME_LIMIT_REASON
        and metadata.get("outcome") == "unmeasurable_within_plan_limits"
    ):
        failures.append(did_not_finish_within_budget_text(budget.point_wall_time_limit_seconds))


def _collect_speed_failures(
    raw: JsonObject,
    precision: JsonObject | None,
    budget: TrainTimeBudget,
    *,
    measured: bool,
    complete: bool,
) -> list[str]:
    metadata = require_object(raw["train_session"], "train_session")
    binding = require_object(raw["binding"], "binding")
    failures: list[str] = []
    if not _correctness_records_bound(binding):
        failures.append("training_numerics_not_verified")
    if not measured:
        failures.append("not_a_measurement")
    finish_growth = require_object(metadata["finish_growth_check"], "finish_growth_check")
    frozen = metadata.get("frozen")
    if (
        measured
        and isinstance(frozen, dict)
        and int(str(frozen["N"])) > 1
        and finish_growth["status"] == "not_assessed"
    ):
        failures.append("finish_growth_not_assessed")
    repeatability = require_object(
        metadata["repeatability_observation"], "repeatability_observation"
    )
    if repeatability["declared_repeatable"] is True and repeatability["mismatch_observed"] is True:
        failures.append("declared_repeatability_mismatch")
    if complete and (precision is None or precision["satisfies_precision_rule"] is not True):
        failures.append("precision_not_satisfied")
    if _spread_beyond_rule(precision):
        prec = require_object(precision, "precision")
        max_ratio = require_object(prec["rule"], "rule")["maximum_ratio"]
        failures.append(
            f"range_over_median_{prec['range_over_median']}_above_maximum_ratio_{max_ratio}"
        )
    _append_limit_and_outcome_failures(
        failures, metadata, budget, measured=measured, complete=complete
    )
    return failures


def _train_speed(
    raw: JsonObject, estimates: list[Decimal]
) -> tuple[JsonObject | None, list[JsonValue], JsonObject, list[str]]:
    parameters = require_object(raw["measurement_parameters"], "parameters")
    budget = TrainTimeBudget.from_parameters(parameters)
    metadata = require_object(raw["train_session"], "train_session")
    rule = require_object(parameters["precision"], "precision")
    measured = raw["report_kind"] == "benchmark"
    complete = (
        measured
        and metadata["outcome"] in _TIMED_OUTCOMES
        and len(estimates) == budget.interval_count
    )
    precision = precision_observation(estimates, rule) if complete else None
    fitness, fitness_failures, fit = _train_fitness(raw, parameters)
    failures = _collect_speed_failures(raw, precision, budget, measured=measured, complete=complete)
    failures = [*failures[:1], *fitness_failures, *failures[1:]]
    keep_time_fit = fitness_failures_allow_keeping_time(
        fitness_failures,
        fit=fit,
        has_overrides=bool(fitness_overrides(require_object(parameters["fitness"], "fitness"))),
    )
    if keep_time_fit:
        failures.extend(_partial_set_labels(metadata, estimates, budget.interval_count))
    publishable = complete or metadata["outcome"] == _OUTSIDE_LIMITS_OUTCOME
    observed = (
        measured
        and keep_time_fit
        and publishable
        and bool(estimates)
        and all(value > 0 for value in estimates)
    )
    speed: JsonObject
    if observed:
        ordered = sorted(estimates)
        speed = {
            "status": "observed",
            "median_ns": decimal_text(median_decimal(ordered)),
            "minimum_ns": decimal_text(ordered[0]),
            "maximum_ns": decimal_text(ordered[-1]),
        }
    elif metadata.get("limit_reason") == "step_safety_limit":
        speed = {"status": "not_measured", "reason": STEP_SAFETY_LIMIT_REASON}
    elif metadata.get("limit_reason") == "scored_run_budget_seconds":
        speed = {
            "status": "not_measured",
            "reason": did_not_finish_within_budget_text(budget.scored_run_budget_seconds),
        }
    elif metadata.get("limit_reason") == POINT_WALL_TIME_LIMIT_REASON:
        speed = {
            "status": "not_measured",
            "reason": did_not_finish_within_budget_text(budget.point_wall_time_limit_seconds),
        }
    else:
        speed = {
            "status": "not_measured",
            "reason": "precision_or_fitness_or_complete_set_not_satisfied",
        }
    return precision, fitness, speed, failures


def _external_memory(raw: JsonObject) -> JsonObject:
    if "external_memory" in raw and isinstance(raw["external_memory"], dict):
        return require_object(raw["external_memory"], "external_memory")
    metadata = require_object(raw["train_session"], "train_session")
    if "intervals" not in metadata:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "train_session metadata missing intervals")
    intervals = require_array(metadata["intervals"], "intervals")
    memories: list[JsonObject] = []
    for item in intervals:
        interval = require_object(item, "interval")
        if not _timed_interval(interval):
            continue
        sample = require_object(interval["sample"], "sample")
        if "external_memory" not in sample:
            raise BenchmarkError(
                "BENCH_MEMORY_RECORD", "timed scored train interval missing external_memory"
            )
        memories.append(require_object(sample["external_memory"], "external_memory"))
    return aggregate_session_memory(
        memories, is_gpu_route=is_gpu_execution(require_object(raw["requested_execution"], "exec"))
    )


def _startup_observations(raw: JsonObject) -> JsonObject:
    metadata = require_object(raw["train_session"], "train_session")
    samples = [
        require_object(require_object(item, "record")["sample"], "sample")
        for item in train_session_observations(metadata)
    ]
    return {
        "preparation_to_ready": [sample["preparation_to_ready"] for sample in samples],
        **session_load_report(
            [*samples, *require_array(raw.get("correctness_samples", []), "correctness samples")]
        ),
    }


def _thread_use(intervals: list[JsonValue]) -> JsonObject:
    samples = [
        require_object(require_object(item, "interval")["sample"], "sample")
        for item in intervals
        if _timed_interval(require_object(item, "interval"))
    ]
    observation = report_thread_use(samples)
    return {} if observation is None else {"engine_thread_use": observation}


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


def _training_proof_scope(raw: JsonObject, binding: JsonObject, metadata: JsonObject) -> JsonObject:
    """Only label observations that use the proof expected for the selected route."""
    engine = require_object(raw["requested_execution"], "execution")["engine_id"]
    comparison = comparison_training_engine(str(engine), binding) is not None
    label = TRAINED_WEIGHTS_LABEL if comparison else None
    samples = list(require_array(raw.get("correctness_samples", []), "correctness samples"))
    samples.extend(
        require_object(item, "observation")["sample"]
        for item in train_session_observations(metadata)
    )
    records = [require_object(metadata["repeatability_observation"], "repeatability")]
    records.extend(
        require_object(require_object(item, "sample")["session_time_budget"], "session record")
        for item in samples
    )
    if any(record.get("training_proof_scope") != label for record in records):
        raise BenchmarkError("BENCH_TRAIN_STATE", "training evidence scope differs from the route")
    return {"training_proof_scope": label} if comparison else {}


def _start_train_estimates(record: JsonObject) -> list[Decimal]:
    sample = require_object(record["sample"], "sample")
    session = require_object(sample["session_time_budget"], "session record")
    durations = session_interval_durations_ns(session)
    if not durations:
        return []
    count = require_integer(
        session["measured_work_count"], 1, TRAIN_SESSION_SAFETY_BOUND, "completed steps"
    )
    return [Decimal(duration) / Decimal(count) for duration in durations]


def _train_duration_extensions(
    parameters: JsonObject,
    metadata: JsonObject,
    intervals: list[JsonValue],
    start_estimates: list[list[Decimal]],
) -> JsonObject:
    budget = TrainTimeBudget.from_parameters(parameters)
    limit = metadata.get("limit_reason")
    spec = DurationReportSpec(
        schedule=budget.start_schedule,
        limit_reason=None if limit is None else str(limit),
    )
    return collect_session_duration_extensions(spec, intervals, start_estimates)


def _training_numerics_label(binding: JsonObject, raw: JsonObject, *, verified: bool) -> str:
    if verified:
        return "training numerics verified for claimed scenario"
    if (
        binding.get("prior_accepted_route_evidence_bound") is True
        and require_object(raw["requested_execution"], "execution").get("compute_dtype") == "bf16"
    ):
        return "training numerics not verified (forward/backward verified)"
    return "training numerics not verified"


def derive_train_session_report(
    raw: JsonObject,
    schema: str,
    identity_fields: tuple[str, ...],
) -> JsonObject:
    """Derive closed trainSessionCellReport or trainSessionBuildCellReport."""
    parameters = require_object(raw["measurement_parameters"], "parameters")
    validate_train_session_parameters(parameters)
    if raw["report_kind"] == "build":
        return build_train_session_report(raw, schema, identity_fields)
    metadata = require_object(raw["train_session"], "train_session")
    binding = require_object(raw["binding"], "binding")
    measured = raw["report_kind"] == "benchmark"
    if "intervals" not in metadata:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "train_session metadata missing intervals")
    intervals = require_array(metadata["intervals"], "intervals")
    start_estimates = [
        _start_train_estimates(require_object(item, "interval")) for item in intervals
    ]
    estimates = [estimate for group in start_estimates for estimate in group]
    precision, fitness, speed, failures = _train_speed(raw, estimates)
    extensions = (
        _train_duration_extensions(parameters, metadata, intervals, start_estimates)
        if measured
        else {}
    )
    speed = apply_equal_start_median(speed, extensions)
    deduped_failures = list(dict.fromkeys(failures))
    verified = _correctness_records_bound(binding)
    qualified = measured and metadata["outcome"] == "scored" and not deduped_failures
    return {
        **{field: raw[field] for field in identity_fields},
        "schema": schema,
        "report_kind": raw["report_kind"],
        "requested_execution": raw["requested_execution"],
        "orchestration_status": "completed",
        "measurement_claim": "none",
        "qualification": "qualified" if qualified else "unqualified",
        "qualification_artifact_binding": "verified_existing_route_records"
        if binding.get("prior_accepted_route_evidence_bound") is True
        else "bytes_only_not_semantic_acceptance",
        "publication_eligible": False,
        "reason": "; ".join(deduped_failures) if deduped_failures else "verified_train_session",
        "measurement_basis": TRAIN_SESSION_BASIS,
        "measurement_parameters": parameters,
        "timing_scope": raw["timing_scope"],
        "route_identity": route_report_identity(binding),
        "prior_accepted_route_evidence_bound": bool(
            binding.get("prior_accepted_route_evidence_bound", False)
        ),
        "measured_workload_evidence_bound": verified,
        "training_numerics_label": _training_numerics_label(binding, raw, verified=verified),
        "training_speed_scope": TRAIN_SPEED_SCOPE,
        **_training_proof_scope(raw, binding, metadata),
        "training_speed": speed,
        "training_energy": {"status": "not_measured", "reason": "implementation_missing"},
        "estimator": TRAIN_ESTIMATOR,
        "interval_estimates_ns_per_step": [decimal_text(value) for value in estimates],
        "precision": precision,
        "fitness": fitness,
        "train_session": metadata,
        "scored_observations": intervals,
        "external_memory": _external_memory(raw),
        "comparisons": [],
        "ipc_diagnostics": raw["ipc_diagnostics"],
        "ipc_subtracted": False,
        "baseline_usage": "internal_only_no_publication"
        if binding.get("prior_accepted_route_evidence_bound") is True
        else "diagnostic_only_no_accepted_route_baseline",
        "permanent_engine_property": False,
        **_startup_observations(raw),
        **extensions,
        **(_interval_telemetry(intervals) if measured else {}),
        **(_thread_use(intervals) if measured else {}),
        **(require_report_run_identity(raw) if measured else {}),
    }


def build_train_session_report(
    raw: JsonObject, schema: str, identity_fields: tuple[str, ...]
) -> JsonObject:
    """Build-only receipt for a training session cell: no execution or memory claim."""
    binding = require_object(raw["binding"], "binding")
    return {
        **{field: raw[field] for field in identity_fields},
        "schema": schema,
        "report_kind": "build",
        "requested_execution": raw["requested_execution"],
        "orchestration_status": "completed",
        "measurement_claim": "none",
        "qualification": "unqualified",
        "qualification_artifact_binding": "bytes_only_not_semantic_acceptance",
        "publication_eligible": False,
        "reason": "build_only_no_engine_execution",
        "measurement_basis": TRAIN_SESSION_BASIS,
        "measurement_parameters": raw["measurement_parameters"],
        "route_identity": route_report_identity(binding),
        "timing_scope": "not_measured",
        "training_speed": {"status": "not_measured", "reason": "build_only_no_engine_execution"},
        "training_energy": {"status": "not_measured", "reason": "build_only_no_engine_execution"},
        "baseline_usage": "not_measured",
    }
