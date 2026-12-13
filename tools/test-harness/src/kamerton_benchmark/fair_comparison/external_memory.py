"""External OS and GPU-driver memory observation disclosure (never engine-reported).

Reads harness-observed ``external_memory`` (steady-step post-warmup per-process) or retained
``memory_observations`` projections and presents main memory and GPU memory as two separate,
never-summed figures. Forbidden engine-reported memory keys fail closed, and device-wide GPU
readings stay ``not_recorded`` while per-process DRM fdinfo readings report ``observed``.
"""

from __future__ import annotations

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_sha256,
    require_string,
)
from ..machine.measurement_memory import validate_external_graphics, validate_external_reading
from ..machine.measurement_memory_observer import GPU_SCOPE, HIGH_WATER_SCOPE
from ..machine.steady_step_memory import (
    MAXIMUM_GPU_POLL_INTERVAL_NS,
    PROCESS_GPU_SCOPE,
    STEADY_MAIN_SCOPE,
)
from ..time_budget.duration_schedule import MAXIMUM_STARTS_PER_POINT

EXTERNAL_MEASUREMENT_ORIGIN = "external_harness_os_and_driver"
_MAXIMUM_BYTES = (1 << 53) - 1
_MAXIMUM_SESSIONS = MAXIMUM_STARTS_PER_POINT
_VALID_DEVICE_KINDS = frozenset({"cpu", "gpu"})
# Closed top-level allowlist for recognized cell report keys; any unrecognized or engine-reported
# memory field is refused fail-closed rather than relying on a partial denylist.
_ALLOWED_REPORT_TOP_LEVEL_FIELDS = frozenset(
    " ".join(
        (
            "adaptive adjacent_pairs aggregate_diagnostic baseline_usage benchmark_fitness_claim",
            "binding_sha256 campaign_id cell_id censored_outcome comparisons decision_digests",
            "declared_cell_ids diagnostic_identity empty_worker_ipc_diagnostic engine_cpu_set",
            "engine_thread_use estimator external_memory final_output_loss_scope fitness",
            "fix_list_flag forward_session hip_readback_scope inference_energy",
            "inference_numerics_label inference_speed inference_speed_scope interval",
            "interval_estimates_ns_per_forward interval_estimates_ns_per_step interval_telemetry",
            "ipc_diagnostics ipc_subtracted ipc_treatment job_id label load_scope load_to_ready",
            "machine measured_workload_evidence_bound measurement_basis measurement_claim",
            "measurement_lock measurement_parameters memory_observations orchestration_only",
            "orchestration_status overhead_cancellation_claim permanent_engine_property plan_id",
            "plan_sha256 precision preparation_scope preparation_to_ready",
            "prior_accepted_route_evidence_bound publication_eligible",
            "qualification qualification_artifact_binding readiness_brackets",
            "real_phase_cell_status reason repeatability report_kind requested_execution",
            "requested_execution_sha256 resource_expectation_status result_identity route_identity",
            "run_mode scaling_check schema scored_observations session_intervals",
            "session_statistics source_checkout start_schedule_summary state_directory_id",
            "steady_state_inference_speed steady_state_training_speed time_to_full_speed",
            "timing_excludes timing_includes timing_scope train_session training training_energy",
            "training_numerics_label training_proof_scope training_speed training_speed_scope",
            "tuning warm_not_stable_sessions warm_slowdown_sessions warmup",
        )
    ).split()
)
_PROJECTION_FIELDS = frozenset(
    {
        "per_sample",
        "run_status",
        "step_count",
        "route_reading",
        "basis",
        "reading",
        "artifact",
        "timed_samples_replaced",
        "attribution",
    }
)
_STEADY_CONTAINER_FIELDS = frozenset(
    {"measurement_origin", "figures_summed", "main_memory", "gpu_memory"}
)
_STEADY_MAIN_FIELDS = frozenset(
    {
        "status",
        "value_bytes",
        "per_session_bytes",
        "clear_refs_reset_applied",
        "sample_count",
        "attempt_count",
        "failure_count",
        "scope",
        "reason",
    }
)
_STEADY_GPU_FIELDS = frozenset(
    {
        "status",
        "value_bytes",
        "vram_bytes",
        "gtt_bytes",
        "per_session_bytes",
        "polling_interval_ns",
        "final_poll_attempted",
        "client_ids_deduplicated",
        "sample_count",
        "attempt_count",
        "failure_count",
        "scope",
        "reason",
    }
)
_ARTIFACT_FIELDS = frozenset({"path", "byte_count", "sha256"})
_PROJECTION_PER_SAMPLE = "authenticated_external_observations_in_sample_records"
_PROJECTION_RUN_STATUSES = frozenset({"succeeded", "failed"})
_PROJECTION_MAX_STEPS = 4096
_PROJECTION_PARITY = {
    "graphics_memory": (
        "largest_sampled_value_not_allocation_peak",
        "visible_device_wide_not_engine_attributed",
    ),
    "process_high_water": (
        "kernel_process_high_water_not_concurrent_tree_peak",
        HIGH_WATER_SCOPE,
    ),
}
_NO_REPORT_REASON = "no completed measurement report exists for this point"
_NO_MEMORY_OBSERVATION_REASON = (
    "no harness external OS or GPU-driver memory observation was recorded in this report"
)
_NO_MAIN_COUNTER_REASON = (
    "external memory projection recorded graphics_memory only; no main memory counter was projected"
)
_NO_GPU_COUNTER_REASON = (
    "external memory projection recorded process_high_water only; no GPU counter was projected"
)
_DEVICE_WIDE_GPU_REASON = (
    f"{GPU_SCOPE}: observed GPU counter is device-wide rather than per-process engine memory; "
    "per-process driver attribution is not yet implemented"
)
_CPU_GPU_REASON = "CPU route has no accelerator device memory"


def _normalize_device_kind(device_kind: str) -> str:
    lowered = device_kind.strip().lower()
    if lowered not in _VALID_DEVICE_KINDS:
        raise BenchmarkError(
            "BENCH_EXTERNAL_MEMORY",
            f"external memory device kind must be cpu or gpu, got {device_kind!r}",
        )
    return lowered


def _refuse_engine_reported_memory(report: JsonObject) -> None:
    disallowed = sorted(set(report) - _ALLOWED_REPORT_TOP_LEVEL_FIELDS)
    if disallowed:
        raise BenchmarkError(
            "BENCH_ENGINE_REPORTED_MEMORY",
            f"unrecognized or engine-reported memory field(s) forbidden: {', '.join(disallowed)}",
        )


def _validate_projection_artifact(raw: JsonValue) -> None:
    if raw is None:
        return
    artifact = require_object(raw, "memory_observations.artifact")
    require_exact_fields(artifact, _ARTIFACT_FIELDS, "memory_observations.artifact")
    require_string(artifact["path"], "memory_observations.artifact.path")
    require_integer(artifact["byte_count"], 1, _MAXIMUM_BYTES, "memory_observations.artifact")
    require_sha256(
        artifact["sha256"],
        "memory_observations.artifact.sha256",
        error_code="BENCH_EXTERNAL_MEMORY",
    )


def _counters_from_projection(
    raw: JsonValue, *, device_kind: str
) -> tuple[JsonObject | None, JsonObject | None]:
    projection = require_object(raw, "memory_observations")
    require_exact_fields(projection, _PROJECTION_FIELDS, "memory_observations")
    if projection["per_sample"] != _PROJECTION_PER_SAMPLE:
        raise BenchmarkError(
            "BENCH_EXTERNAL_MEMORY",
            f"memory_observations.per_sample must be {_PROJECTION_PER_SAMPLE!r}",
        )
    if projection["run_status"] not in _PROJECTION_RUN_STATUSES:
        raise BenchmarkError(
            "BENCH_EXTERNAL_MEMORY",
            f"unsupported memory_observations.run_status {projection['run_status']!r}",
        )
    require_integer(
        projection["step_count"], 1, _PROJECTION_MAX_STEPS, "memory_observations.step_count"
    )
    if projection["timed_samples_replaced"] is not False:
        raise BenchmarkError(
            "BENCH_EXTERNAL_MEMORY",
            "memory_observations.timed_samples_replaced must be false",
        )
    _validate_projection_artifact(projection["artifact"])
    route_reading = require_string(projection["route_reading"], "memory_observations.route_reading")
    expected = _PROJECTION_PARITY.get(route_reading)
    if expected is None:
        raise BenchmarkError(
            "BENCH_EXTERNAL_MEMORY",
            f"unsupported memory_observations.route_reading {route_reading!r}",
        )
    expected_basis, expected_attribution = expected
    if projection["basis"] != expected_basis:
        raise BenchmarkError(
            "BENCH_EXTERNAL_MEMORY",
            f"memory_observations.basis must be {expected_basis!r} for {route_reading}",
        )
    if projection["attribution"] != expected_attribution:
        raise BenchmarkError(
            "BENCH_EXTERNAL_MEMORY",
            f"memory_observations.attribution must be {expected_attribution!r} for {route_reading}",
        )
    if device_kind == "cpu" and route_reading == "graphics_memory":
        raise BenchmarkError(
            "BENCH_EXTERNAL_MEMORY",
            "CPU route memory_observations must not carry graphics_memory",
        )
    reading = require_object(projection["reading"], "memory_observations.reading")
    if route_reading == "process_high_water":
        validate_external_reading(reading, HIGH_WATER_SCOPE)
        return dict(reading), None
    validate_external_graphics(reading)
    return None, dict(reading)


def _validate_per_session_bytes(raw: JsonValue, label: str, *, allow_null: bool) -> list[int]:
    sessions = require_array(raw, label)
    if allow_null:
        if len(sessions) > _MAXIMUM_SESSIONS:
            raise BenchmarkError("BENCH_EXTERNAL_MEMORY", f"{label} exceeds maximum sessions")
    elif not 1 <= len(sessions) <= _MAXIMUM_SESSIONS:
        raise BenchmarkError("BENCH_EXTERNAL_MEMORY", f"{label} session count out of range")
    values: list[int] = []
    for item in sessions:
        if item is None and allow_null:
            continue
        values.append(require_integer(item, 1, _MAXIMUM_BYTES, f"{label} entry"))
    return values


def _validate_steady_main(raw: JsonValue) -> JsonObject:
    reading = require_object(raw, "external_memory.main_memory")
    require_exact_fields(reading, _STEADY_MAIN_FIELDS, "external_memory.main_memory")
    if reading["scope"] != STEADY_MAIN_SCOPE:
        raise BenchmarkError(
            "BENCH_EXTERNAL_MEMORY", f"steady main memory scope must be {STEADY_MAIN_SCOPE!r}"
        )
    samples = require_integer(
        reading["sample_count"], 0, _MAXIMUM_BYTES, "steady main sample_count"
    )
    attempts = require_integer(
        reading["attempt_count"], samples, _MAXIMUM_BYTES, "steady main attempt_count"
    )
    require_integer(reading["failure_count"], 0, attempts, "steady main failure_count")
    status = require_string(reading["status"], "external_memory.main_memory.status")
    if status == "observed":
        value = require_integer(
            reading["value_bytes"], 1, _MAXIMUM_BYTES, "steady main value_bytes"
        )
        sessions = _validate_per_session_bytes(
            reading["per_session_bytes"], "steady main per_session_bytes", allow_null=False
        )
        if max(sessions) != value or samples < 1:
            raise BenchmarkError(
                "BENCH_EXTERNAL_MEMORY",
                "observed steady main memory value_bytes must match per_session_bytes maximum",
            )
        if reading["clear_refs_reset_applied"] is not True or reading["reason"] is not None:
            raise BenchmarkError(
                "BENCH_EXTERNAL_MEMORY",
                "observed steady main memory requires clear_refs_reset_applied=true "
                "and reason=null",
            )
    elif status == "unknown":
        if reading["value_bytes"] is not None:
            raise BenchmarkError(
                "BENCH_EXTERNAL_MEMORY", "unknown steady main memory must have null value_bytes"
            )
        _validate_per_session_bytes(
            reading["per_session_bytes"], "steady main per_session_bytes", allow_null=True
        )
        require_string(reading["reason"], "unavailable steady main memory reason")
    else:
        raise BenchmarkError("BENCH_EXTERNAL_MEMORY", f"unsupported main status {status!r}")
    return dict(reading)


def _validate_steady_gpu(raw: JsonValue) -> JsonObject:
    reading = require_object(raw, "external_memory.gpu_memory")
    require_exact_fields(reading, _STEADY_GPU_FIELDS, "external_memory.gpu_memory")
    if reading["scope"] != PROCESS_GPU_SCOPE:
        raise BenchmarkError(
            "BENCH_EXTERNAL_MEMORY", f"steady GPU memory scope must be {PROCESS_GPU_SCOPE!r}"
        )
    require_integer(
        reading["polling_interval_ns"],
        1,
        MAXIMUM_GPU_POLL_INTERVAL_NS,
        "steady GPU polling_interval_ns",
    )
    if reading["client_ids_deduplicated"] is not True:
        raise BenchmarkError(
            "BENCH_EXTERNAL_MEMORY", "steady GPU memory requires client_ids_deduplicated=true"
        )
    samples = require_integer(reading["sample_count"], 0, _MAXIMUM_BYTES, "steady GPU sample_count")
    attempts = require_integer(
        reading["attempt_count"], samples, _MAXIMUM_BYTES, "steady GPU attempt_count"
    )
    require_integer(reading["failure_count"], 0, attempts, "steady GPU failure_count")
    status = require_string(reading["status"], "external_memory.gpu_memory.status")
    if status == "observed":
        if reading["final_poll_attempted"] is not True or reading["reason"] is not None:
            raise BenchmarkError(
                "BENCH_EXTERNAL_MEMORY",
                "observed steady GPU memory requires final_poll_attempted=true and reason=null",
            )
        value = require_integer(reading["value_bytes"], 1, _MAXIMUM_BYTES, "steady GPU value_bytes")
        vram = require_integer(reading["vram_bytes"], 0, _MAXIMUM_BYTES, "steady GPU vram_bytes")
        gtt = require_integer(reading["gtt_bytes"], 0, _MAXIMUM_BYTES, "steady GPU gtt_bytes")
        if vram + gtt != value or samples < 1:
            raise BenchmarkError(
                "BENCH_EXTERNAL_MEMORY",
                "observed steady GPU value_bytes must equal vram_bytes + gtt_bytes "
                "with samples >= 1",
            )
        sessions = _validate_per_session_bytes(
            reading["per_session_bytes"], "steady GPU per_session_bytes", allow_null=False
        )
        if max(sessions) != value:
            raise BenchmarkError(
                "BENCH_EXTERNAL_MEMORY",
                "observed steady GPU value_bytes must match per_session_bytes maximum",
            )
    elif status == "unknown":
        if (
            reading["value_bytes"] is not None
            or reading["vram_bytes"] is not None
            or reading["gtt_bytes"] is not None
        ):
            raise BenchmarkError(
                "BENCH_EXTERNAL_MEMORY", "unknown steady GPU memory must have null byte counters"
            )
        _validate_per_session_bytes(
            reading["per_session_bytes"], "steady GPU per_session_bytes", allow_null=True
        )
        require_string(reading["reason"], "unavailable steady GPU memory reason")
    else:
        raise BenchmarkError("BENCH_EXTERNAL_MEMORY", f"unsupported GPU status {status!r}")
    return dict(reading)


def _counters_from_steady_memory(
    raw: JsonValue, *, device_kind: str
) -> tuple[JsonObject | None, JsonObject | None]:
    container = require_object(raw, "external_memory")
    require_exact_fields(container, _STEADY_CONTAINER_FIELDS, "external_memory")
    if container["measurement_origin"] != EXTERNAL_MEASUREMENT_ORIGIN:
        raise BenchmarkError("BENCH_EXTERNAL_MEMORY", "external_memory measurement_origin differs")
    if container["figures_summed"] is not False:
        raise BenchmarkError(
            "BENCH_EXTERNAL_MEMORY", "external_memory figures_summed must be false"
        )
    main = _validate_steady_main(container["main_memory"])
    raw_gpu = container["gpu_memory"]
    if device_kind == "cpu":
        if raw_gpu is not None:
            raise BenchmarkError(
                "BENCH_EXTERNAL_MEMORY", "CPU route external_memory must not carry gpu_memory"
            )
        return main, None
    gpu = None if raw_gpu is None else _validate_steady_gpu(raw_gpu)
    return main, gpu


def _main_memory_section(
    process_hwm: JsonObject | None, *, report_present: bool, source: str | None
) -> JsonObject:
    if process_hwm is not None and process_hwm["status"] == "observed":
        return {"status": "observed", "process_high_water": process_hwm, "reason": None}
    if not report_present:
        reason = _NO_REPORT_REASON
    elif source is None:
        reason = _NO_MEMORY_OBSERVATION_REASON
    elif process_hwm is None:
        reason = _NO_MAIN_COUNTER_REASON
    else:
        reason = require_string(process_hwm["reason"], "main memory unavailable reason")
    return {"status": "not_recorded", "process_high_water": process_hwm, "reason": reason}


def _gpu_memory_section(
    graphics: JsonObject | None, *, device_kind: str, report_present: bool, source: str | None
) -> JsonObject:
    if device_kind == "cpu":
        return {"status": "not_applicable", "graphics_memory": None, "reason": _CPU_GPU_REASON}
    if (
        graphics is not None
        and graphics["status"] == "observed"
        and graphics.get("scope") == PROCESS_GPU_SCOPE
    ):
        return {"status": "observed", "graphics_memory": graphics, "reason": None}
    if not report_present:
        reason = _NO_REPORT_REASON
    elif source is None:
        reason = _NO_MEMORY_OBSERVATION_REASON
    elif graphics is None:
        reason = _NO_GPU_COUNTER_REASON
    elif graphics["status"] == "observed":
        reason = _DEVICE_WIDE_GPU_REASON
    else:
        reason = require_string(graphics["reason"], "graphics_memory unavailable reason")
    return {"status": "not_recorded", "graphics_memory": graphics, "reason": reason}


def extract_external_memory(report: JsonObject | None, *, device_kind: str) -> JsonObject:
    """Extract separate, never-summed harness external main and GPU memory observations."""
    normalized_device = _normalize_device_kind(device_kind)
    if report is None:
        return {
            "source": None,
            "measurement_origin": EXTERNAL_MEASUREMENT_ORIGIN,
            "figures_summed": False,
            "main_memory": _main_memory_section(None, report_present=False, source=None),
            "gpu_memory": _gpu_memory_section(
                None, device_kind=normalized_device, report_present=False, source=None
            ),
        }
    _refuse_engine_reported_memory(report)
    if "external_memory" in report and report["external_memory"] is not None:
        source: str | None = "external_memory"
        process_hwm, graphics = _counters_from_steady_memory(
            report["external_memory"], device_kind=normalized_device
        )
    elif "memory_observations" in report and report["memory_observations"] is not None:
        source = "memory_observations"
        process_hwm, graphics = _counters_from_projection(
            report["memory_observations"], device_kind=normalized_device
        )
    else:
        source = None
        process_hwm, graphics = None, None
    return {
        "source": source,
        "measurement_origin": EXTERNAL_MEASUREMENT_ORIGIN,
        "figures_summed": False,
        "main_memory": _main_memory_section(process_hwm, report_present=True, source=source),
        "gpu_memory": _gpu_memory_section(
            graphics, device_kind=normalized_device, report_present=True, source=source
        ),
    }


__all__ = [
    "EXTERNAL_MEASUREMENT_ORIGIN",
    "extract_external_memory",
]
