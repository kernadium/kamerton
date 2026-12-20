# Joined route admission; owner=Python harness
"""Ordinary capability admission, with actual producer, route and working-memory binding."""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from typing import NamedTuple

from ..comparison.identity import PYTORCH_ENGINE_ID
from ..comparison.route_authority import verify_comparison_capability_registrations
from ..forward_session.parameters import is_session, session_observations
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    parse_json_bytes,
    read_regular_file,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
    validate_public_document,
    validate_relative_path,
)
from ..machine.machine_identity import RunIdentityObserver, add_run_identity
from ..machine.measurement_cpu import record_processor_windows
from ..models import TRAIN_SCOPE, BenchmarkCell
from ..ordinary.ordinary_requests import capability_request
from ..results.evidence import verify_dotnet_capabilities, verify_resident_forward_rows
from ..runtime.pytorch_fp32_guard import (
    PyTorchTimingRoute,
    evaluate_pytorch_fp32_timing_guard,
    require_pytorch_fp32_timing_admission,
)
from ..runtime.registered_runtime_gpu import RuntimeObservation, verify_registered_gpu_observation
from ..runtime.route_inputs import closed_environment, cpp_build_intent
from ..runtime.source_binding import bound_source_environment, source_projection
from ..runtime.standalone_cpu_build import standalone_cpu_flag
from ..storage.capability_payloads import verify_capability_payloads
from ..streams import verify_stream_record
from ..supervision.worker import WorkerClient
from ..time_budget.time_budget_core import is_train_session, train_session_observations
from ..tuning.tuning_history import raw_tuning_context
from .capability_answers import verify_route_capability_answers
from .fitness_plan_overrides import fitness_thresholds
from .measurement_inference_inputs import (
    RESIDENT_FORWARD_SEQUENCE,
    resident_forward_observation,
    unsupported_inference,
)
from .measurement_parameters import decimal_parameter
from .measurement_work import StorageContext, require_successful_completion
from .session_measurement import SESSION_TIMING_SCOPE, session_configuration

_REPEATABILITY_DECLARATIONS = frozenset({"repeatable", "not_repeatable", "unsupported"})

__all__ = [
    "PyTorchTimingRoute",
    "SessionStartObservers",
    "authenticated_route_repeatability",
    "evaluate_pytorch_fp32_timing_guard",
    "probe_route",
    "query_capabilities",
    "require_pytorch_fp32_timing_admission",
    "route_repeatability_declared",
    "session_start_boundary",
    "verified_capabilities",
    "verify_measurement_binding",
    "verify_resident_support_observation",
    "verify_route_capability_answers",
    "verify_route_probe",
    "verify_untimed_response",
    "verify_untimed_terminal",
]


def _timing_scope(raw: JsonObject) -> str:
    parameters = require_object(raw["measurement_parameters"], "parameters")
    if "tuning" in raw:
        context = raw_tuning_context(raw)
        if context["stage"] == "arm_memory":
            return "untimed_functional_protocol_smoke"
        if session_configuration(context)["transport"] == "ordinary_session":
            return SESSION_TIMING_SCOPE
        return TRAIN_SCOPE
    if (
        raw["report_kind"] == "benchmark"
        and (is_session(parameters) or is_train_session(parameters))
        and not unsupported_inference(raw)
    ):
        return SESSION_TIMING_SCOPE
    if raw["report_kind"] == "benchmark" and not unsupported_inference(raw):
        return TRAIN_SCOPE
    return "not_measured"


def verify_measurement_binding(raw: JsonObject, cell: BenchmarkCell) -> None:
    """Join the admitted producer, invocation scope and retained live-lock boundaries."""
    declaration = require_object(cell.route_binding, "plan binding")
    intent = cpp_build_intent(declaration, cell.engine_id, cell.operation, cell.phase_id)
    binding = require_object(raw["binding"], "binding")
    names: tuple[str, ...] = ("argv", "qualification", "gpu_device_path")
    if intent is None:
        names += ("build_outputs", "producer_identity_sha256")
    if (
        any(binding[name] != declaration[name] for name in names)
        or standalone_cpu_flag(binding) != standalone_cpu_flag(declaration)
        or binding["environment"]
        != bound_source_environment(
            closed_environment(require_object(declaration["environment"], "declared environment")),
            source_projection(binding),
        )
        or binding["requested_execution"] != raw["requested_execution"]
    ):
        raise BenchmarkError("BENCH_BINDING_REPLAY", "actual route and declared binding differ")
    measured = raw["report_kind"] == "benchmark"
    if raw["timing_scope"] != _timing_scope(raw):
        raise BenchmarkError("BENCH_MEAS_SCOPE", "wrong timing basis")
    if measured:
        _verify_measured_locks(raw)


def _verify_measured_locks(raw: JsonObject) -> None:
    lock = require_object(raw["measurement_lock"], "held measurement lock")
    parameters = require_object(raw["measurement_parameters"], "parameters")
    if lock["resolved_path"] != parameters["lock_identity"]:
        raise BenchmarkError("BENCH_MEASUREMENT_LOCK", "selected shared inode differs")
    start_lock = require_object(
        require_object(raw["session_start"], "session start")["lock"], "session lock"
    )
    if any(start_lock[name] != lock[name] for name in ("device", "inode")):
        raise BenchmarkError("BENCH_MEASUREMENT_LOCK", "session start lost lock")
    for value in require_array(raw["pairs"], "pairs"):
        pair = require_object(value, "pair")
        if any(
            _boundary_lost_lock(pair, boundary, lock, "live lock")
            for boundary in ("before", "after")
            if boundary in pair or "adaptive" not in raw
        ):
            raise BenchmarkError("BENCH_MEASUREMENT_LOCK", "comparison boundary lost lock")
    if "forward_session" in raw:
        _verify_interval_locks(
            session_observations(require_object(raw["forward_session"], "forward session")),
            lock,
        )
    if "train_session" in raw:
        _verify_interval_locks(
            train_session_observations(require_object(raw["train_session"], "train session")),
            lock,
        )


def _boundary_lost_lock(
    parent: JsonObject, boundary: str, lock: JsonObject, description: str
) -> bool:
    held = require_object(require_object(parent[boundary], "boundary")["lock"], description)
    return any(held[name] != lock[name] for name in ("device", "inode"))


def _verify_interval_locks(observations: list[JsonValue], lock: JsonObject) -> None:
    """Every calibration, reference, and scored session retains the same held common lock."""
    for value in observations:
        record = require_object(value, "interval")
        if any(
            _boundary_lost_lock(record, boundary, lock, "lock") for boundary in ("before", "after")
        ):
            raise BenchmarkError("BENCH_MEASUREMENT_LOCK", "interval boundary lost lock")


def probe_route(
    storage: StorageContext,
    cell: BenchmarkCell,
    worker: WorkerClient,
    binding: JsonObject,
    *,
    runtime_observation: RuntimeObservation | None = None,
) -> JsonObject | None:
    query_capabilities(storage, cell, worker, binding, runtime_observation)
    try:
        return verify_route_probe(
            storage.directory,
            cell.requested_execution,
            binding,
            inference=cell.operation == "forward",
            runtime_observation=runtime_observation,
        )
    except BenchmarkError as error:
        if error.code == "BENCH_CAPABILITY_EVIDENCED_FALSE":
            storage.store.create_once_json(
                storage.directory / "capabilities/admission-error.json",
                {"code": error.code, "message": str(error)},
            )
        raise


def query_capabilities(
    storage: StorageContext,
    cell: BenchmarkCell,
    worker: WorkerClient,
    binding: JsonObject,
    runtime_observation: RuntimeObservation | None,
) -> None:
    """Run and retain the untimed capability query for the bound route; it verifies nothing."""
    store, bundle = storage
    directory = store.create_directory(
        bundle.relative_to(store.root) / "capabilities/outputs"
    ).parent
    request = capability_request(
        "request-" + sha256_bytes(canonical_json_bytes(binding)), cell.requested_execution
    )
    store.create_once_json(directory / "request.json", request)
    response = worker.execute(
        "capabilities",
        cell.effective_preparation_timeout_seconds,
        "capabilities",
        measure=False,
        deadline_ns=runtime_observation.deadline_ns if runtime_observation is not None else None,
    )
    store.create_once_json(directory / "worker-response.json", response)
    require_successful_completion(response, work_dir=directory)


def verify_route_probe(
    bundle: Path,
    execution: JsonObject,
    binding: JsonObject,
    *,
    inference: bool = False,
    runtime_observation: RuntimeObservation | None = None,
) -> JsonObject | None:
    capabilities = verified_capabilities(
        bundle, execution, binding, runtime_observation=runtime_observation
    )
    if inference:
        return resident_forward_observation(capabilities, execution)
    _require_training_residency(capabilities, execution)
    return None


def verified_capabilities(
    bundle: Path,
    execution: JsonObject,
    binding: JsonObject,
    *,
    runtime_observation: RuntimeObservation | None = None,
) -> JsonObject:
    """Every envelope, producer, answer, dtype and device join; residency is the caller's."""
    directory = bundle / "capabilities"
    verify_untimed_response(directory)
    request = load_json(directory / "request.json", "capability request", canonical=True)
    expected = capability_request(
        "request-" + sha256_bytes(canonical_json_bytes(binding)), execution
    )
    if request != expected:
        raise BenchmarkError(
            "BENCH_ROUTE_CAPABILITY", "capability request differs from bound route"
        )
    report = load_json(directory / "outputs/report.json", "capability report", canonical=True)
    validate_public_document(
        Path(__file__).resolve().parents[5], "cell-artifact-manifest.schema.json", report
    )
    if (
        report["status"] != "success"
        or report["exit_code"] != 0
        or report["verb"] != "capabilities"
        or report["requested_execution"] != execution
        or report["resolved_execution"] != execution
        or report["request_id"] != request["request_id"]
        or report["request_sha256"] != sha256_bytes(read_regular_file(directory / "request.json"))
        or report["inputs"] != []
    ):
        raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "capability envelope/route differs")
    outputs = require_array(report["outputs"], "capability outputs")
    if len(outputs) != 1:
        raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "capability output denominator differs")
    output = require_object(outputs[0], "capability artifact")
    declared = require_object(
        require_array(request["expected_outputs"], "declarations")[0], "declaration"
    )
    if any(
        output[name] != declared[name] for name in ("name", "path", "contract_id", "media_type")
    ):
        raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "capability declaration differs")
    path = validate_relative_path(str(output["path"]), "capability artifact")
    evidence = _capability_evidence(directory / path, output, binding)
    if runtime_observation is not None:
        verify_registered_gpu_observation(
            runtime_observation.root,
            runtime_observation.identity,
            report,
            evidence,
            authenticate_live_files=runtime_observation.authenticate_live_files,
        )
    if execution["engine_id"] in {"dotnet_educational", "dotnet_optimized"}:
        verify_dotnet_capabilities(request, report, evidence, output, binding)
    else:
        verify_route_capability_answers(report, evidence, output, execution)
    capabilities = require_object(report["capabilities"], "capabilities")
    if execution["engine_id"] == PYTORCH_ENGINE_ID:
        verify_comparison_capability_registrations(bundle, binding, capabilities, execution)
    _require_selected_dtype_support(capabilities, execution)
    verify_resident_forward_rows(capabilities, evidence)
    return capabilities


def _require_training_residency(capabilities: JsonObject, execution: JsonObject) -> None:
    residency = [
        require_object(value, "residency")
        for value in require_array(capabilities["training_state_residency"], "residency")
        if require_object(value, "residency").get("resolved_execution") == execution
    ]
    if len(residency) != 1 or residency[0]["status"] != "implemented":
        raise BenchmarkError("BENCH_TRAIN_RESIDENCY", "actual route lacks working-memory training")


def route_repeatability_declared(capabilities: JsonObject, execution: JsonObject) -> bool:
    """Return True iff the authenticated PROTOCOL-001 repeatability row declares repeatable."""
    rows = [
        require_object(value, "repeatability row")
        for value in require_array(capabilities["repeatability"], "repeatability")
        if require_object(value, "repeatability row").get("resolved_execution") == execution
    ]
    if len(rows) != 1:
        raise BenchmarkError(
            "BENCH_ROUTE_CAPABILITY",
            "authenticated capabilities require one repeatability row for the route",
        )
    declaration = require_string(rows[0]["declaration"], "repeatability declaration")
    if declaration not in _REPEATABILITY_DECLARATIONS:
        raise BenchmarkError(
            "BENCH_ROUTE_CAPABILITY", f"unsupported repeatability declaration {declaration!r}"
        )
    return declaration == "repeatable"


def authenticated_route_repeatability(
    bundle: Path, execution: JsonObject, binding: JsonObject
) -> bool:
    """Re-authenticate bundle capabilities and read the route's repeatability declaration."""
    return route_repeatability_declared(
        verified_capabilities(bundle, execution, binding), execution
    )


def _require_selected_dtype_support(capabilities: JsonObject, execution: JsonObject) -> None:
    """Stop only on authenticated required-type negatives, never optional or unknown answers."""
    predicates = [
        require_object(value, "predicate")
        for value in require_array(capabilities["predicate_rows"], "predicates")
    ]
    prefix = ".".join(str(execution[name]) for name in ("engine_id", "backend_id", "provider_id"))
    for dtype in sorted({str(execution[name]) for name in ("compute_dtype", "storage_dtype")}):
        identity = f"{prefix}.{dtype}.type_present"
        rows = [row for row in predicates if row["predicate_id"] == identity]
        if len(rows) != 1:
            raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "selected dtype predicate is absent")
        if rows[0]["predicate_value"] is False:
            diagnostic: JsonObject = {
                "capability_predicate_id": identity,
                "predicate_value": False,
                "evidence_reference": rows[0]["evidence_reference"],
            }
            raise BenchmarkError(
                "BENCH_CAPABILITY_EVIDENCED_FALSE", canonical_json_bytes(diagnostic).decode("utf-8")
            )


def _capability_evidence(path: Path, output: JsonObject, binding: JsonObject) -> JsonObject:
    payload = read_regular_file(path)
    if output["sha256"] != sha256_bytes(payload) or output["byte_count"] != str(len(payload)):
        raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "capability artifact identity differs")
    evidence = parse_json_bytes(payload, "actual capability producer")
    if canonical_json_bytes(evidence) != payload:
        raise BenchmarkError("BENCH_JSON_CANONICAL", "capability evidence is not canonical")
    if evidence.get("producer_identity_sha256") != binding["producer_identity_sha256"]:
        raise BenchmarkError(
            "BENCH_ROUTE_CAPABILITY", "capability producer differs from declared build identity"
        )
    verify_capability_payloads(path, evidence)
    return evidence


def verify_resident_support_observation(bundle: Path, raw: JsonObject) -> None:
    """Reuse authenticated discovery and compare the retained raw observation exactly."""
    observed = verify_route_probe(
        bundle,
        require_object(raw["requested_execution"], "execution"),
        require_object(raw["binding"], "binding"),
        inference=True,
    )
    if raw[RESIDENT_FORWARD_SEQUENCE] != observed:
        raise BenchmarkError(
            "BENCH_ROUTE_CAPABILITY", "retained resident support observation differs"
        )


def verify_untimed_response(directory: Path) -> JsonObject:
    """Authenticate the retained supervised capabilities/preparation completion."""
    response = load_json(directory / "worker-response.json", "untimed response", canonical=True)
    if (
        response["status"] != "succeeded"
        or response["exit_code"] != 0
        or response["duration_ns"] is not None
        or response["timing_scope"] != "untimed_functional_protocol_smoke"
        or response["descendant_cleanup_status"] != "linux_subreaper_procfs_no_survivor_observed"
    ):
        raise BenchmarkError("BENCH_ENGINE_EXIT", "untimed admission/preparation did not join")
    for name in ("stdout", "stderr"):
        verify_stream_record(directory, response[name], "untimed " + name)
    return response


def verify_untimed_terminal(raw: JsonObject, inventory: dict[str, JsonObject]) -> bool:
    """An authenticated unsupported route must have no initialization or sampling evidence."""
    has_samples = any(
        raw[name] for name in ("warmup", "pairs", "correctness_samples", "ipc_diagnostics")
    ) or any(path.startswith(("samples/", "preparation/")) for path in inventory)
    if raw["report_kind"] == "build":
        if has_samples:
            raise BenchmarkError("BENCH_MEAS_MODE", "build-only result contains samples")
        return True
    if unsupported_inference(raw):
        if raw["timing_scope"] != "not_measured" or has_samples:
            raise BenchmarkError(
                "BENCH_ROUTE_CAPABILITY", "unsupported route contains execution/timing evidence"
            )
        return True
    return False


class SessionStartObservers(NamedTuple):
    # Takes the CPU busy maximum; returns every window observed, the deciding one last.
    processor_use: Callable[[Decimal], list[JsonObject]]
    boundary: Callable[[JsonObject, JsonObject, JsonObject], JsonObject]
    # Takes the checkout, engine and graphics device path; returns the run identity records.
    identity: RunIdentityObserver | None = None


def session_start_boundary(
    root: Path,
    cell: BenchmarkCell,
    lock: JsonObject | None,
    parameters: JsonObject | None = None,
    *,
    observers: SessionStartObservers,
) -> JsonObject:
    # Route probing imports this owner; defer only the fixed route module until invocation.
    routes = import_module(__package__ + ".measurement_routes")
    declaration = require_object(cell.route_binding, "actual route binding")
    row, _layout = routes._layout_row(root, cell)
    route = routes._route_identity(row, cell)
    gpu_path = declaration["gpu_device_path"]
    routes.validate_gpu_path(cell.requested_execution, gpu_path, route=route)
    if lock is None:
        raise BenchmarkError("BENCH_MEASUREMENT_LOCK", "session start without shared ownership")
    fitness = fitness_thresholds(parameters)
    cpu_windows = (
        observers.processor_use(decimal_parameter(fitness["cpu_busy_percent_max"], "CPU maximum"))
        if "cpu_busy_percent_max" in fitness
        else None
    )
    boundary = observers.boundary(
        cell.requested_execution, {"route": route, "gpu_device_path": gpu_path}, lock
    )
    if cpu_windows is not None:
        host = require_object(boundary["host"], "session-start host")
        record_processor_windows(host, cpu_windows)
        require_object(host["load"], "recorded load")["basis"] = (
            "recorded_not_a_cpu_start_predicate"
        )
        boundary["policy_selection"] = "selected_MEAS_FITNESS_processor_use"
    if observers.identity is not None:
        add_run_identity(boundary, root, cell.engine_id, observers.identity)
    return boundary
