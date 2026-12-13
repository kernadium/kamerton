"""Untimed existing init/forward/capabilities protocol, never Julia-private evaluation."""

from __future__ import annotations

import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import cast

from ..comparison.identity import PYTORCH_ENGINE_ID
from ..comparison.startup_forward import verify_startup_forward
from ..compiler_inputs.cpp import cpp_producer_digest
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    parse_json_bytes,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
    validate_relative_path,
)
from ..measurement.measurement_admission import (
    probe_route,
    verify_route_probe,
    verify_untimed_response,
)
from ..measurement.measurement_work import (
    PreparationContext,
    StorageContext,
    prepare_workload,
    require_successful_completion,
)
from ..models import BenchmarkCell
from ..ordinary.ordinary_train import consume_completion
from ..storage.payload_records import retain_payload_records
from ..storage.store import FileStore
from ..supervision.worker import LaunchBinding, WorkerClient
from . import runtime_identity
from .forward_probe_request import prepare_probe_forward
from .interpreted_runtime_contract import assemble_interpreted_producer
from .registered_runtime import (
    RegisteredLaunch,
    capture_registered_runtime,
    reported_blas_setting,
    require_registered_probe,
    verify_registered_runtime_producer,
)
from .registered_runtime_gpu import RuntimeObservation
from .route_inputs import authenticated_reference
from .runtime_identity import RuntimeQuery
from .source_binding import bound_source_environment, require_consumed_versions, source_projection

type SnapshotDecoder = tuple[Callable[[JsonObject], list[JsonObject]], type[Exception]]

# Basic CLI refusals remain available without the optional numerical decoder package.
_snapshot_decoder: SnapshotDecoder | None
try:
    from kamerton_canonical.runner.protocol.producer_records import producer_snapshots
    from kamerton_canonical.runner.protocol.record_errors import RecordAdmissionError
except ModuleNotFoundError as missing_package:
    if missing_package.name != "kamerton_canonical":
        raise
    _snapshot_decoder = None
else:
    _snapshot_decoder = (producer_snapshots, RecordAdmissionError)


def _probe_cell(query: RuntimeQuery) -> BenchmarkCell:
    execution = require_object(query.execution, "probe execution")
    reference = require_object(query.training_profile, "probe workload")
    profile = parse_json_bytes(authenticated_reference(query.root, reference), "probe workload")
    return BenchmarkCell(
        cell_id="runtime-probe",
        engine_id=query.engine_id,
        backend_id=require_string(execution["backend_id"], "backend"),
        profile_id="runtime-probe",
        phase_id="ordinary_train_session_completed_work_v1",
        operation="forward" if profile.get("optimizer_configuration") is None else "train",
        requested_execution=execution,
        estimated_memory_bytes=1,
        timeout_seconds=query.timeout_seconds,
        iteration_batch_size=1,
        training_profile=reference,
    )


def _snapshot_producer(
    directory: Path, execution: JsonObject, source: JsonObject, *, replay: bool = False
) -> JsonObject:
    decoder = _snapshot_decoder
    if decoder is None:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "canonical snapshot decoder is unavailable")
    validate_snapshots, admission_error = decoder
    report = consume_completion(directory, generic=True, accept_records=replay)
    try:
        snapshots = validate_snapshots(report)
    except admission_error as error:
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "public forward snapshot is malformed"
        ) from error
    # consume_completion's ordinary forward schema already requires exactly one snapshot.
    snapshot = require_object(snapshots[0], "forward snapshot")
    require_consumed_versions(snapshot, source)
    if snapshot["snapshot_identity"] != {
        "producer_verb": "forward",
        "phase": "forward",
        "type": "activation_cache_v1",
        "payload_artifact_name": "activation_cache",
    } or snapshot["execution_identities"] != {
        "requested_execution": execution,
        "resolved_execution": execution,
    }:
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "probe snapshot belongs to another phase or route"
        )
    return require_object(snapshot["producer_identity"], "public producer")


def python_forward_producer(
    root: Path, directory: Path, execution: JsonObject, identity: JsonObject
) -> JsonObject:
    """Ranked engines attest via snapshots; eager PyTorch attests via its capability output."""
    if identity["engine_id"] != PYTORCH_ENGINE_ID:
        return _snapshot_producer(directory / "forward", execution, identity)
    verify_startup_forward(directory, execution)
    # This expectation is independent of what the engine subsequently says in capabilities.
    return assemble_interpreted_producer(
        root,
        PYTORCH_ENGINE_ID,
        identity,
        require_array(identity["runtime_attestation"], "toolchain"),
    )


# The probe's record of the BLAS setting the eager CPU engine reported for itself. The shipped
# launcher sets its own OpenBLAS threads, so the launch environment in command.json does not
# state the threads the engine ran; this record does.
_BLAS_RECORD = "blas-setting.json"


def _reported_blas(directory: Path, execution: JsonObject) -> JsonObject | None:
    """Read the BLAS setting the engine reported in the probe's retained capability evidence.

    The probe has already authenticated these capability files; this reads only the one
    reported setting, which the probe records beside its launch command.
    """
    capabilities = directory / "capabilities"
    report = load_json(capabilities / "outputs/report.json", "capability report", canonical=True)
    output = require_object(require_array(report["outputs"], "outputs")[0], "capability artifact")
    path = validate_relative_path(require_string(output["path"], "evidence path"), "evidence")
    evidence = load_json(
        capabilities / path,
        "capability evidence",
        canonical=True,
    )
    executed = require_string(evidence.get("executed_runtime_identity"), "executed runtime")
    return reported_blas_setting(execution, executed)


def _store_probe_launch(
    store: FileStore, query: RuntimeQuery, source: JsonObject, launch: RegisteredLaunch
) -> None:
    store.create_once_json(store.root / "source.json", source)
    store.create_once_json(
        store.root / "command.json",
        {
            "argv": [str(query.interpreter)],
            "environment": cast(JsonObject, query.environment),
            "launcher": launch.launcher,
            "shell_interpreter": launch.shell,
        },
    )


def _probe_storage(query: RuntimeQuery) -> tuple[Path, FileStore]:
    """Keep the real launch directory separate from descriptor-anchored owned storage."""
    if query.log_directory is None:
        parent = query.root / "build/benchmark/runtime-probes"
        parent.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="probe-", dir=parent))
    else:
        directory = query.log_directory
    store = (
        FileStore(directory)
        if query.storage_owner is None
        else query.storage_owner.child_store(directory)
    )
    return directory, store


def execute_untimed_forward_probe(
    query: RuntimeQuery,
    storage: StorageContext,
    cell: BenchmarkCell,
    worker: WorkerClient,
    deadline: int,
) -> None:
    """Prepare, execute and retain one ordinary forward before authenticating its producer."""
    profile = prepare_workload(
        query.root,
        storage,
        cell,
        PreparationContext(
            worker,
            {"workload_steps": 2, "inference_cycle_length": 1},
            deadline,
            forward_probe=True,
        ),
    )
    prepare_probe_forward(
        query.root, storage, profile, cell.requested_execution, engine_id=query.engine_id
    )
    response = worker.execute(
        "forward",
        cell.effective_preparation_timeout_seconds,
        "forward",
        measure=False,
        deadline_ns=deadline,
    )
    storage.store.create_once_json(storage.store.root / "forward/worker-response.json", response)
    require_successful_completion(response, work_dir=storage.store.root / "forward")


def query_cpp_producer(
    query: RuntimeQuery,
    cell: BenchmarkCell,
    descriptor: int,
    binding: JsonObject,
    receipt: JsonObject,
) -> str:
    """Observe the built native producer through existing untimed public protocol work."""
    source = source_projection(binding)
    directory, store = _probe_storage(query)
    deadline = time.perf_counter_ns() + query.timeout_seconds * 1_000_000_000
    try:
        store.create_once_json(store.root / "source.json", source)
        store.create_once_json(
            store.root / "command.json", _cpp_probe_launch(binding, query.timeout_seconds)
        )
        storage = StorageContext(store, store.root)
        with WorkerClient.for_route(
            descriptor,
            require_string(binding["executable_sha256"], "native executable"),
            directory,
            LaunchBinding(
                query.engine_id,
                tuple(
                    require_string(value, "argv")
                    for value in require_array(binding["argv"], "argv")
                ),
                query.environment,
            ),
        ) as worker:
            execute_untimed_forward_probe(query, storage, cell, worker, deadline)
        producer = _snapshot_producer(directory / "forward", cell.requested_execution, source)
        digest = cpp_producer_digest(producer, binding, receipt=receipt)
        store.create_once_json(store.root / "producer.json", producer)
        retain_probe_records(store)
        if runtime_identity.source_identity(query.root, engine_id=query.engine_id) != source:
            raise BenchmarkError(
                "BENCH_ENGINE_SOURCE", "source changed during native producer probe"
            )
        return digest
    finally:
        store.close()


def retain_probe_records(store: FileStore) -> None:
    """After the producer is authenticated, keep records of the probe's large weights and cache.

    Nothing reads these bytes afterwards: the producer identity comes from the forward report's
    snapshot record. The cache is still requested because the protocol emits that snapshot only
    with a declared ``activation_cache`` output.
    """
    for relative in ("preparation", "forward"):
        retain_payload_records(store, store.root / relative)


def _cpp_probe_launch(binding: JsonObject, timeout_seconds: int) -> JsonObject:
    return {
        **{
            name: binding[name]
            for name in ("argv", "environment", "executable_byte_count", "executable_sha256")
        },
        "timeout_seconds": timeout_seconds,
    }


def verify_cpp_producer_probe(
    directory: Path, binding: JsonObject, receipt: JsonObject, *, timeout_seconds: int
) -> None:
    """Replay the actual snapshot and invocation custody without reading original live files."""
    source = source_projection(binding)
    if load_json(directory / "source.json", "native source", canonical=True) != source or load_json(
        directory / "command.json", "native launch", canonical=True
    ) != _cpp_probe_launch(binding, timeout_seconds):
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "native producer launch/source differs")
    for relative in ("preparation", "forward"):
        verify_untimed_response(directory / relative)
        consume_completion(directory / relative, generic=True, accept_records=True)
    producer = _snapshot_producer(
        directory / "forward",
        require_object(binding["requested_execution"], "execution"),
        source,
        replay=True,
    )
    if load_json(directory / "producer.json", "native producer", canonical=True) != producer or (
        cpp_producer_digest(producer, binding, receipt=receipt)
        != binding["producer_identity_sha256"]
    ):
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "native producer snapshot identity differs")


def query_registered_runtime(query: RuntimeQuery) -> JsonObject:
    """Same shipping prefix and inherited campaign lock; all three calls are untimed."""
    require_registered_probe(query)
    source = runtime_identity.source_identity(query.root, engine_id=query.engine_id)
    query = replace(query, environment=bound_source_environment(query.environment, source))
    launch = RegisteredLaunch.capture(query)
    launcher, shell = launch.launcher, launch.shell
    cell = _probe_cell(query)
    started_ns = time.perf_counter_ns()
    deadline_ns = started_ns + query.timeout_seconds * 1_000_000_000
    directory, store = _probe_storage(query)
    descriptor = os.open(query.interpreter, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    expired_step = "init"
    try:
        storage = StorageContext(store=store, directory=store.root)
        _store_probe_launch(store, query, source, launch)
        with WorkerClient.for_route(
            descriptor,
            require_string(launcher["sha256"], "launcher digest"),
            directory,
            LaunchBinding(query.engine_id, (str(query.interpreter),), query.environment, shell),
        ) as worker:
            profile = prepare_workload(
                query.root,
                storage,
                cell,
                PreparationContext(
                    worker,
                    {"workload_steps": 2, "inference_cycle_length": 1}
                    if cell.operation == "forward"
                    else {"workload_steps": 1},
                    deadline_ns,
                    forward_probe=True,
                ),
            )
            expired_step = "forward"
            prepare_probe_forward(
                query.root, storage, profile, cell.requested_execution, engine_id=query.engine_id
            )
            response = worker.execute(
                "forward",
                cell.effective_preparation_timeout_seconds,
                "forward",
                measure=False,
                deadline_ns=deadline_ns,
            )
            store.create_once_json(store.root / "forward/worker-response.json", response)
            require_successful_completion(response, work_dir=store.root / "forward")
            producer = _snapshot_producer(directory / "forward", cell.requested_execution, source)
            identity = capture_registered_runtime(query, producer, source, launch=launch)
            expired_step = "capabilities"
            probe_route(
                storage,
                cell,
                worker,
                {"producer_identity_sha256": sha256_bytes(canonical_json_bytes(producer))},
                runtime_observation=RuntimeObservation(
                    query.root, identity, deadline_ns, authenticate_live_files=True
                ),
            )
            blas = _reported_blas(directory, cell.requested_execution)
            if blas is not None:
                store.create_once_json(store.root / _BLAS_RECORD, blas)
            retain_probe_records(store)
        if source != runtime_identity.source_identity(query.root, engine_id=query.engine_id):
            raise BenchmarkError(
                "BENCH_RUNTIME_IDENTITY", "source changed during public producer probe"
            )
        store.create_once_json(store.root / "runtime-identity.json", identity)
        return identity
    except BenchmarkError as error:
        if error.code in {"BENCH_ADAPTIVE_WALL_LIMIT", "BENCH_ENGINE_TIMEOUT"}:
            _raise_probe_timeout(store, error, query.timeout_seconds, started_ns, expired_step)
        raise
    finally:
        os.close(descriptor)
        store.close()


def _raise_probe_timeout(
    store: FileStore,
    error: BenchmarkError,
    timeout_seconds: int,
    started_ns: int,
    expired_step: str,
) -> None:
    timeout = BenchmarkError(
        "BENCH_RUNTIME_PROBE_TIMEOUT", "public runtime probe exhausted its shared invocation bound"
    )
    store.create_once_json(
        store.root / "probe-timeout.json",
        {
            "code": timeout.code,
            "reason": str(timeout),
            "timeout_seconds": timeout_seconds,
            "expired_step": expired_step,
            "duration_seconds": (time.perf_counter_ns() - started_ns) / 1_000_000_000,
        },
    )
    raise timeout from error


def verify_registered_probe(
    directory: Path,
    binding: JsonObject,
    identity: JsonObject,
    *,
    authenticate_live_files: bool,
) -> None:
    """Replay retained public artifacts; neither engines nor a future registry are consulted."""
    source = load_json(directory / "source.json", "independent source", canonical=True)
    if source != source_projection(binding):
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "probe source differs from bound checkout")
    execution = require_object(binding["requested_execution"], "execution")
    if load_json(directory / "command.json", "probe command", canonical=True) != {
        "argv": binding["argv"],
        "environment": binding["environment"],
        "launcher": identity["launcher"],
        "shell_interpreter": identity["shell_interpreter"],
    }:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "probe launch differs from timed route")
    for relative in ("preparation", "forward"):
        verify_untimed_response(directory / relative)
        consume_completion(directory / relative, generic=True, accept_records=True)
    producer = _snapshot_producer(directory / "forward", execution, source, replay=True)
    verify_registered_runtime_producer(identity, producer)
    if load_json(directory / "runtime-identity.json", "actual runtime", canonical=True) != identity:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "retained protocol runtime tuple changed")
    verify_route_probe(
        directory,
        execution,
        {"producer_identity_sha256": binding["producer_identity_sha256"]},
        runtime_observation=RuntimeObservation(
            Path(require_string(binding["repository_root"], "source root")),
            identity,
            authenticate_live_files=authenticate_live_files,
        ),
    )
    record = directory / _BLAS_RECORD
    recorded = (
        load_json(record, "recorded BLAS setting", canonical=True) if record.exists() else None
    )
    if recorded != _reported_blas(directory, execution):
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "recorded BLAS setting differs from the engine's report"
        )
