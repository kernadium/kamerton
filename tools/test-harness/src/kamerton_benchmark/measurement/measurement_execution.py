"""Real registered routes through the existing supervised ordinary transaction worker."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import NamedTuple

from ..adaptive.adaptive_budget import mark_publication_overflow, publication_projection
from ..adaptive.adaptive_checkpoints import record_adaptive_completion
from ..adaptive.adaptive_parameters import (
    MAXIMUM_EVIDENCE_BYTES,
    MAXIMUM_EVIDENCE_FILES,
)
from ..forward_session.parameters import (
    SESSION_TIMING_SCOPE,
    is_session,
    session_settings,
)
from ..forward_session.reference_record import seal_forward_correctness_bundles
from ..forward_session.reference_weights import keep_initial_weights
from ..forward_session.time_budget_collection import (
    TimeBudgetCollector,
    collect_time_budget_correctness,
)
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    descriptor_identity,
    load_json,
    read_regular_file,
    require_integer,
    require_object,
    sha256_bytes,
)
from ..machine.machine_identity import observe_run_identity
from ..machine.measurement_cpu import observe_processor_use
from ..machine.measurement_cpu import require_processor_window as _require_processor_window
from ..machine.measurement_fitness import measurement_boundary
from ..machine.readiness import observe_readiness
from ..models import TRAIN_SCOPE, BenchmarkCell, BenchmarkPlan, is_measured_job
from ..publication.wall_cost import PointWallObserver
from ..results.verify import verify_result_bundle
from ..runtime.standalone_cpu_build import standalone_cpu_flag
from ..storage.artifacts import create_manifest, sync_tree
from ..storage.payload_records import retain_payload_records
from ..storage.store import FileStore
from ..supervision.worker import WorkerClient
from ..train_session.collection import TrainSessionCollector, collect_train_session_correctness
from ..train_session.parameters import (
    is_train_session,
    train_time_budget_settings,
)
from ..tuning.tuning_invocation import collect_tuning_invocation
from ..tuning.tuning_parameters import tuning_context
from .measurement_admission import SessionStartObservers, probe_route
from .measurement_admission import session_start_boundary as _session_start_boundary
from .measurement_inference_inputs import RESIDENT_FORWARD_SEQUENCE, unsupported_inference
from .measurement_inputs import retain_route_inputs
from .measurement_memory_run import collect_memory_run
from .measurement_parameters import records_only
from .measurement_report import RAW_SCHEMA, derive_measurement_report
from .measurement_routes import (
    MeasurementRouteStorage,
    preflight_route_rocm,
    prepare_measurement_route,
    reverify_measurement_route,
)
from .measurement_samples import run_measurement_sample, sample_scope
from .measurement_state_records import finish_point, record_point
from .measurement_work import (
    PreparationContext,
    StorageContext,
    preflight_measurement,
    prepare_workload,
)

__all__ = ["measurement_boundary"]


class CellWork(NamedTuple):
    plan: BenchmarkPlan
    cell: BenchmarkCell


class CellAttempt(NamedTuple):
    attempt_id: str
    lock: JsonObject | None
    adaptive_context: JsonObject | None = None
    build_origin: tuple[Path, JsonObject, str] | None = None


@dataclass(frozen=True, slots=True)
class MeasurementContext:
    root: Path
    store: FileStore
    bundle: Path
    plan: BenchmarkPlan
    cell: BenchmarkCell
    profile: JsonObject
    expected: JsonObject
    binding: JsonObject
    lock: JsonObject | None
    worker: WorkerClient
    attempt_id: str
    history: list[JsonValue] | None = None
    session_start: JsonObject | None = None
    adaptive_context: JsonObject | None = None
    deadline_ns: int | None = None


# source-exception: rules=SOURCE_FUNCTION_SIZE; reason=One route transaction; owner=Python harness
def run_measurement_cell(
    root: Path,
    store: FileStore,
    work: CellWork,
    expected: JsonObject,
    attempt: CellAttempt,
) -> tuple[Path, bool]:
    attempt_id, lock = attempt.attempt_id, attempt.lock
    plan, cell = work
    if is_measured_job(plan) and lock is None:
        raise BenchmarkError("BENCH_MEASUREMENT_LOCK", "real measurement requires held common lock")
    preflight_route_rocm(root, cell)
    cost = PointWallObserver(enabled=plan.report_kind == "benchmark")
    history = preflight_measurement(root, plan, cell, store, attempt.adaptive_context)
    bundle = store.create_work_directory(str(expected["job_id"]), cell.cell_id)
    store.create_once_bytes(bundle / "plan.json", read_regular_file(root / plan.source_path))
    cost.mark("initialization")
    session_start = (
        session_start_boundary(root, cell, lock, plan.measurement_parameters)
        if is_measured_job(plan)
        else None
    )
    if session_start is not None and "cpu_busy_percent_max" in require_object(
        require_object(plan.measurement_parameters, "parameters")["fitness"], "fitness"
    ):
        store.create_once_json(bundle / "session-start.json", session_start)
        _require_processor_window(
            session_start, require_object(plan.measurement_parameters, "parameters")
        )
    cost.mark("fitness")
    route_storage = (
        store
        if attempt.build_origin is None
        else MeasurementRouteStorage(store, attempt.build_origin, str(expected["campaign_id"]))
    )
    binding = prepare_measurement_route(
        root,
        cell,
        bundle / "build-logs",
        measured=is_measured_job(plan),
        storage_owner=route_storage,
    )
    cost.mark("initialization")
    try:
        storage = StorageContext(store=store, directory=bundle)
        retain_route_inputs(root, storage, binding.binding)
        store.create_once_json(bundle / "binding.json", binding.binding)
        readiness = observe_readiness(estimated_memory_bytes=cell.estimated_memory_bytes)
        store.create_once_json(bundle / "readiness.json", readiness)
        cost.mark("ready")
        observations: JsonObject = {
            "warmup": [],
            "pairs": [],
            "correctness_samples": [],
            "ipc_diagnostics": [],
        }
        if plan.report_kind != "build":
            with binding.open_worker(bundle, cell.engine_id) as worker:
                observations = prepare_measurement_observations(
                    MeasurementContext(
                        root=root,
                        store=store,
                        bundle=bundle,
                        plan=plan,
                        cell=cell,
                        profile={},
                        expected=expected,
                        binding=binding.binding,
                        lock=lock,
                        worker=worker,
                        attempt_id=f"{attempt_id}.{cell.cell_id}",
                        history=history,
                        session_start=session_start,
                        adaptive_context=attempt.adaptive_context,
                    )
                )
        cost.mark("collection")
        if descriptor_identity(binding.executable_fd)[1] != binding.executable_sha256:
            raise BenchmarkError(
                "BENCH_ENGINE_EXECUTABLE", "launch host changed during measurement"
            )
        reverify_measurement_route(
            root,
            binding.binding,
            log_directory=bundle / "runtime-recheck",
            storage_owner=store,
            timeout_seconds=cell.effective_preparation_timeout_seconds,
        )
    finally:
        os.close(binding.executable_fd)
    cost.mark("finish")
    raw: JsonObject = {
        **expected,
        **observations,
        "schema": RAW_SCHEMA,
        "report_kind": plan.report_kind,
        "binding": binding.binding,
        "readiness": readiness,
        "binding_sha256": sha256_bytes(canonical_json_bytes(binding.binding)),
        "requested_execution": cell.requested_execution,
        "requested_execution_sha256": sha256_bytes(canonical_json_bytes(cell.requested_execution)),
        "measurement_parameters": plan.measurement_parameters,
        "measurement_lock": lock,
        "timing_scope": TRAIN_SCOPE
        if plan.report_kind == "benchmark"
        and not unsupported_inference(
            {
                **observations,
                "requested_execution": cell.requested_execution,
                "measurement_parameters": plan.measurement_parameters,
            }
        )
        else "not_measured",
        "publication_eligible": False,
        "qualification": "unqualified",
    }
    if "tuning" in observations:
        sample = require_object(observations["tuning"], "tuning")["sample"]
        raw["timing_scope"] = (
            "untimed_functional_protocol_smoke"
            if sample is None
            else require_object(sample, "sample")["timing_scope"]
        )
    elif (
        (
            is_session(require_object(plan.measurement_parameters, "parameters"))
            or is_train_session(require_object(plan.measurement_parameters, "parameters"))
        )
        and plan.report_kind == "benchmark"
        and not unsupported_inference(raw)
    ):
        raw["timing_scope"] = SESSION_TIMING_SCOPE
    _finish_and_publish(root, StorageContext(store=store, directory=bundle), work, raw)
    published, won = _publish(store, bundle, expected, cell.cell_id, attempt_id)
    cost.mark("finish")
    if won and cost.enabled:
        cost.retain(store, published, raw)
    return published, won


def _finish_and_publish(
    root: Path, storage: StorageContext, work: CellWork, raw: JsonObject
) -> None:
    """Persist initial-weight/state records, seal correctness before manifest, then publish."""
    store, bundle = storage
    parameters = require_object(work.plan.measurement_parameters, "parameters")
    if (
        records_only(parameters)
        and not (is_train_session(parameters) and work.plan.report_kind != "benchmark")
        and not unsupported_inference(raw)
    ):
        _finish_point(store, bundle, raw)
    elif (bundle / "preparation/request.json").exists():
        # Every sample has consumed the initial weights; keep their record, not a copy.
        retain_payload_records(store, bundle / "preparation")
    correctness_bundles = seal_forward_correctness_bundles(root, store, bundle, raw)
    _publish_bundle_documents(root, storage, work, raw, correctness_bundles)


def _finish_point(store: FileStore, bundle: Path, raw: JsonObject) -> None:
    """Keep the engine's initial weights for reference answers before they are disposed."""
    keep_initial_weights(store, bundle, raw)
    finish_point(store, bundle, raw)


def prepare_measurement_observations(context: MeasurementContext) -> JsonObject:
    """Authenticate discovery before initialization; unsupported inference never samples."""
    parameters = require_object(context.plan.measurement_parameters, "parameters")
    tuning = tuning_context(context.adaptive_context)
    if tuning is not None:
        context = replace(
            context,
            deadline_ns=require_integer(
                tuning["deadline_ns"], 1, (1 << 63) - 1, "comparison deadline"
            ),
        )
    if records_only(parameters) and not (
        is_train_session(parameters) and context.plan.report_kind == "correctness"
    ):
        if context.plan.report_kind != "benchmark":
            raise BenchmarkError(
                "BENCH_MEAS_MODE", "state records require a diagnostic measurement"
            )
        context.worker.enable_measurement_state_records()
    storage = StorageContext(store=context.store, directory=context.bundle)
    support = probe_route(storage, context.cell, context.worker, context.binding)
    observations: JsonObject = {}
    if context.cell.operation == "forward":
        observations[RESIDENT_FORWARD_SEQUENCE] = support
        if support is None or support.get("status") != "implemented":
            return {
                **observations,
                "warmup": [],
                "pairs": [],
                "correctness_samples": [],
                "ipc_diagnostics": [],
                "session_start": context.session_start,
            }
    profile = prepare_workload(
        context.root,
        storage,
        context.cell,
        PreparationContext(
            worker=context.worker, parameters=parameters, deadline_ns=context.deadline_ns
        ),
    )
    prepared = replace(context, profile=profile)
    observations.update(collect_measurement(prepared))
    if (
        records_only(parameters)
        and (not is_train_session(parameters) or tuning is not None)
        and (tuning is None or tuning["supplemental_run"] == "one_step_check")
    ):
        collect_memory_run(prepared, observations)
    return observations


def publish_measurement_documents(
    root: Path,
    store: FileStore,
    bundle: Path,
    work: CellWork,
    raw: JsonObject,
) -> None:
    """Account final documents before create-once writing; retain completed out-of-plan sets."""
    _publish_bundle_documents(root, StorageContext(store=store, directory=bundle), work, raw, None)


def _publish_bundle_documents(
    root: Path,
    storage: StorageContext,
    work: CellWork,
    raw: JsonObject,
    correctness_bundles: list[JsonValue] | None,
) -> None:
    store, bundle = storage
    plan, cell = work
    parameters = require_object(plan.measurement_parameters, "parameters")
    bounds = (
        None
        if unsupported_inference(raw) or "tuning" in raw
        else train_time_budget_settings(parameters)
        if is_train_session(parameters)
        else session_settings(parameters)
        if is_session(parameters)
        else None
    )
    for _projection in range(2):
        report = derive_measurement_report(raw, policy_root=root)
        manifest = create_manifest(bundle, plan, cell, raw, correctness_bundles)
        documents, file_count, total_bytes = publication_projection(bundle, raw, report, manifest)
        if file_count > MAXIMUM_EVIDENCE_FILES or total_bytes > MAXIMUM_EVIDENCE_BYTES:
            raise BenchmarkError(
                "BENCH_ARTIFACT_BUDGET", "final documents exceed the unchanged hard bundle caps"
            )
        if bounds is None or (
            file_count <= int(str(bounds["evidence_file_limit"]))
            and total_bytes <= int(str(bounds["evidence_byte_limit"]))
        ):
            break
        mark_publication_overflow(raw)
    for name, payload in documents.items():
        store.create_once_bytes(bundle / name, payload)


def _publish(
    store: FileStore, bundle: Path, expected: JsonObject, cell_id: str, attempt_id: str
) -> tuple[Path, bool]:
    verify_result_bundle(bundle, expected=expected, require_result_directory=False)
    sync_tree(bundle)
    destination = (
        store.result_path(str(expected["job_id"]), cell_id)
        / f"result-{expected['result_identity']}"
    )
    won = store.publish_directory(bundle, destination, expected, attempt_id)
    if won:
        raw = load_json(
            destination / "raw.json", "published measurement", canonical=True, document_kind="raw"
        )
        if "forward_session" in raw and raw["report_kind"] == "benchmark":
            record_adaptive_completion(store, raw, destination)
    if not won:
        verify_result_bundle(destination, expected=expected)
    return destination, won


def _collect_sessions(context: MeasurementContext) -> JsonObject:
    """The shared forward time-budget method, with a separate correctness run."""
    execute = partial(run_measurement_sample, measure=context.plan.report_kind == "benchmark")
    scope = sample_scope(context)
    if context.plan.report_kind == "correctness":
        return collect_time_budget_correctness(context, scope, execute)
    return TimeBudgetCollector(context, scope, execute, measurement_boundary).collect()


def _collect_train_sessions(context: MeasurementContext) -> JsonObject:
    """The ordinary_train_session_completed_work_v1 method, with separate correctness runs."""
    execute = partial(run_measurement_sample, measure=context.plan.report_kind == "benchmark")
    scope = sample_scope(context)
    if context.plan.report_kind == "correctness":
        return collect_train_session_correctness(context, scope, execute)
    return TrainSessionCollector(context, scope, execute, measurement_boundary).collect()


def collect_measurement(context: MeasurementContext) -> JsonObject:
    plan = context.plan
    parameters = require_object(plan.measurement_parameters, "parameters")
    if records_only(parameters) and not (
        is_train_session(parameters) and plan.report_kind == "correctness"
    ):
        record_point(context)
    if tuning_context(context.adaptive_context) is not None:
        return collect_tuning_invocation(
            context, partial(run_measurement_sample, measure=True), measurement_boundary
        )
    if is_train_session(parameters):
        return _collect_train_sessions(context)
    if is_session(parameters):
        return _collect_sessions(context)
    raise BenchmarkError("BENCH_MEAS_PHASE", "unknown explicit measurement basis")


def session_start_boundary(
    root: Path, cell: BenchmarkCell, lock: JsonObject | None, parameters: JsonObject | None = None
) -> JsonObject:
    standalone_cpu = (
        standalone_cpu_flag(cell.route_binding) if isinstance(cell.route_binding, dict) else False
    )
    return _session_start_boundary(
        root,
        cell,
        lock,
        parameters,
        observers=SessionStartObservers(
            observe_processor_use,
            measurement_boundary,
            partial(observe_run_identity, standalone_cpu=standalone_cpu),
        ),
    )
