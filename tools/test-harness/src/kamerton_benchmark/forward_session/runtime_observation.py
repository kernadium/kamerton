"""Explicit untimed first-use observation and launch-free replay of existing runtime evidence."""

from __future__ import annotations

import os
import tempfile
import time
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ..comparison.identity import PYTORCH_ENGINE_ID
from ..comparison.route_authority import COMPARISON_LAYOUT_PATH
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    parse_json_bytes,
    read_regular_file,
    require_array,
    require_exact_fields,
    require_object,
    require_string,
    sha256_bytes,
)
from ..machine.measurement_cpu import observe_processor_use, require_processor_window
from ..machine.measurement_fitness import assess_fitness, measurement_boundary
from ..measurement.fitness_plan_overrides import (
    attach_fitness_overrides,
    parse_fitness_override_mapping,
)
from ..measurement.measurement_admission import (
    SessionStartObservers,
    probe_route,
    session_start_boundary,
    verify_route_probe,
)
from ..measurement.measurement_parameters import FITNESS_OVERRIDES_FIELD, parse_fitness_overrides
from ..measurement.measurement_routes import validate_gpu_path
from ..measurement.measurement_timeouts import explicit_timeout_seconds
from ..measurement.measurement_work import StorageContext
from ..models import BenchmarkCell
from ..runtime.benchmark_source_tree import BenchmarkSourceError, input_tree_file
from ..runtime.interpreted_runtime import (
    capture_runtime_identity,
    interpreted_producer_from_facts,
    query_runtime_identity,
    verify_runtime_identity,
    verify_runtime_producer,
    verify_runtime_query_receipt,
)
from ..runtime.registered_runtime import capture_registered_runtime, has_registered_runtime
from ..runtime.registered_runtime_probe import (
    execute_untimed_forward_probe,
    python_forward_producer,
    verify_registered_probe,
)
from ..runtime.routes import admitted_julia_route
from ..runtime.runtime_identity import RuntimeQuery, source_identity
from ..runtime.source_binding import bound_source_environment
from ..runtime.standalone_cpu_build import (
    STANDALONE_CPU_BUILD_FIELD,
    effective_standalone_cpu_build,
    require_rocm_preflight,
)
from ..storage.artifacts import file_record
from ..storage.queue_authority import machine_lock
from ..storage.store import FileStore
from ..supervision.worker import LaunchBinding, WorkerClient
from .parameters import SESSION_BASIS
from .runtime_routes import runtime_environment, runtime_outputs, runtime_route, uses_runtime

if TYPE_CHECKING:
    from .plan_preparation import SessionSettings


FITNESS_OVERRIDES_ARTIFACT = "fitness-overrides.json"
FITNESS_OVERRIDES_SCHEMA = "kamerton.fitness-overrides/v1"


def require_runtime_route(execution: JsonObject) -> None:
    """A settings file is not evidence that an unavailable source route became implemented."""
    if execution["engine_id"] == "julia":
        admitted_julia_route("julia", execution)


def _with_fitness_overrides(parameters: JsonObject, overrides: dict[str, str]) -> JsonObject:
    updated = deepcopy(parameters)
    if overrides:
        attach_fitness_overrides(
            require_object(updated["fitness"], "fitness"),
            {FITNESS_OVERRIDES_FIELD: cast(JsonObject, overrides)},
        )
    return updated


@dataclass(frozen=True, slots=True)
class ObservationOptions:
    gpu_device_path: Path | None = None
    fitness_overrides: tuple[str, ...] = ()
    standalone_cpu_build: bool = False


@dataclass(frozen=True, slots=True)
class _ObservationSetup:
    root: Path
    settings: SessionSettings
    parameters: JsonObject
    parsed_overrides: dict[str, str]
    source: JsonObject
    interpreter: Path
    environment: dict[str, str]
    gpu_path: str | None
    standalone_cpu: bool = False


def _observe_in_store(
    setup: _ObservationSetup,
    owner: FileStore,
    storage: StorageContext,
    directory: Path,
    lock: JsonObject,
) -> None:
    preparation = import_module(__package__ + ".plan_preparation")
    root, settings = setup.root, setup.settings
    store, boundary = storage
    workload = preparation._write_workload(root, store, directory.relative_to(root), settings)
    cell = _observation_cell(
        settings,
        workload,
        setup.gpu_path,
        setup.parameters,
        standalone_cpu=setup.standalone_cpu,
    )
    effective_settings = (
        replace(
            settings,
            document={**settings.document, "measurement_parameters": setup.parameters},
        )
        if setup.parsed_overrides
        else settings
    )
    _guard_observation(root, store, cell, effective_settings, lock)
    if setup.parsed_overrides:
        store.create_once_json(
            store.root / FITNESS_OVERRIDES_ARTIFACT,
            {
                "schema": FITNESS_OVERRIDES_SCHEMA,
                FITNESS_OVERRIDES_FIELD: cast(JsonObject, setup.parsed_overrides),
            },
        )
    prep_timeout = cell.effective_preparation_timeout_seconds
    registered = has_registered_runtime(settings.engine_id)
    query = RuntimeQuery(
        root,
        setup.interpreter,
        settings.engine_id,
        setup.environment,
        boundary if registered else boundary / "runtime-query",
        execution=settings.execution if registered else None,
        training_profile=workload,
        storage_owner=owner,
        timeout_seconds=prep_timeout,
    )
    deadline = time.perf_counter_ns() + prep_timeout * 1_000_000_000
    identity = query_runtime_identity(query)
    if registered:
        # The registered query retained init, cached forward and capabilities.
        _require_resident(
            boundary,
            settings.execution,
            _observation_capability_binding(root, identity, identity["producer"]),
        )
    else:
        _observe_python(query, cell, StorageContext(store, boundary), identity, deadline)
        store.create_once_json(store.root / "source.json", setup.source)
        # Existing identity kind, retained last; no new runtime receipt schema.
        store.create_once_json(store.root / "runtime-identity.json", identity)
    if (
        source_identity(root, engine_id=settings.engine_id, standalone_cpu=setup.standalone_cpu)
        != setup.source
    ):
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "source changed during observation")


def observe_session_runtime(
    root: Path,
    settings_path: Path,
    lock_path: Path,
    *,
    options: ObservationOptions | None = None,
) -> JsonObject:
    """Launch existing ordinary probes under the common lock; never collect timing samples."""
    options = ObservationOptions() if options is None else options
    preparation = import_module(__package__ + ".plan_preparation")
    root = root.resolve(strict=True)
    settings: SessionSettings = preparation.load_session_settings(root, settings_path)
    if not uses_runtime(settings.engine_id):
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "this native route needs no runtime probe")
    require_runtime_route(settings.execution)
    parsed_overrides = (
        parse_fitness_overrides(list(options.fitness_overrides))
        if options.fitness_overrides
        else {}
    )
    parameters = _with_fitness_overrides(
        require_object(settings.document["measurement_parameters"], "parameters"),
        parsed_overrides,
    )
    gpu_path = None if options.gpu_device_path is None else str(options.gpu_device_path)
    route_row = runtime_route(root, settings.execution)
    validate_gpu_path(settings.execution, gpu_path, route=route_row)
    standalone_cpu = effective_standalone_cpu_build(
        root,
        settings.engine_id,
        settings.execution,
        requested=options.standalone_cpu_build,
        route=route_row,
    )
    base_environment = preparation._child_environment(root)
    if not standalone_cpu:
        require_rocm_preflight(
            root,
            settings.engine_id,
            settings.execution,
            route=route_row,
            environment=base_environment,
        )
    argv, _outputs, _locks = runtime_outputs(root, settings.engine_id)
    source = source_identity(root, engine_id=settings.engine_id, standalone_cpu=standalone_cpu)
    child = runtime_environment(root, settings.execution, base_environment)
    setup = _ObservationSetup(
        root=root,
        settings=settings,
        parameters=parameters,
        parsed_overrides=parsed_overrides,
        source=source,
        interpreter=Path(argv[0]),
        environment=bound_source_environment(child, source),
        gpu_path=gpu_path,
        standalone_cpu=standalone_cpu,
    )
    # Never create an observation folder, or launch anything, while another machine owner runs.
    with machine_lock(lock_path) as lock:
        parent = root / "build/benchmark/runtime-observations"
        parent.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix=settings.plan_id + "-", dir=parent))
        with closing(FileStore(parent)) as owner:
            # The attempt is a real child boundary; keep its writes anchored to a child store.
            boundary = owner.create_directory(Path(directory.name))
            with closing(owner.child_store(boundary)) as store:
                _observe_in_store(setup, owner, StorageContext(store, boundary), directory, lock)
    return {
        "kind": "observe_session_runtime",
        "runtime_observation": file_record(root, directory / "runtime-identity.json"),
        "settings": file_record(root, settings.path),
        "engine_executed": True,
        "timed": False,
        "measurement_claim": "none",
        "publication_eligible": False,
    }


def _observation_cell(
    settings: SessionSettings,
    workload: JsonObject,
    gpu_path: str | None,
    parameters: JsonObject,
    *,
    standalone_cpu: bool = False,
) -> BenchmarkCell:
    cell = require_object(settings.document["cell"], "cell")
    timeout = int(str(cell["timeout_seconds"]))
    return BenchmarkCell(
        cell_id=settings.plan_id,
        engine_id=settings.engine_id,
        backend_id=str(settings.execution["backend_id"]),
        profile_id="runtime-observation",
        operation="forward",
        phase_id=SESSION_BASIS,
        requested_execution=settings.execution,
        estimated_memory_bytes=int(str(cell["estimated_memory_bytes"])),
        iteration_batch_size=int(str(cell["iteration_batch_size"])),
        timeout_seconds=timeout,
        training_profile=workload,
        route_binding={
            "gpu_device_path": gpu_path,
            **({STANDALONE_CPU_BUILD_FIELD: True} if standalone_cpu else {}),
        },
        preparation_timeout_seconds=explicit_timeout_seconds(
            parameters, "preparation_timeout_seconds"
        ),
    )


def _validate_guard_boundary(boundary: JsonObject, parameters: JsonObject) -> None:
    require_processor_window(boundary, parameters)
    thresholds = deepcopy(require_object(parameters["fitness"], "fitness"))
    profile = require_object(
        require_object(boundary["host"], "host")["power_profile"], "power profile"
    )
    if profile["status"] != "observed":
        raise BenchmarkError(
            "BENCH_FITNESS", "runtime observation cannot observe the power profile"
        )
    thresholds["power_profile"] = profile["value"]
    fitness = assess_fitness(boundary, boundary, thresholds)
    if fitness["satisfies_explicit_unselected_thresholds"] is not True:
        raise BenchmarkError(
            "BENCH_MEAS_FITNESS", "runtime observation requires fit shared resources"
        )


def _guard_observation(
    root: Path, store: FileStore, cell: BenchmarkCell, settings: SessionSettings, lock: JsonObject
) -> None:
    parameters = require_object(settings.document["measurement_parameters"], "parameters")
    boundary = session_start_boundary(
        root,
        cell,
        lock,
        parameters,
        observers=SessionStartObservers(observe_processor_use, measurement_boundary),
    )
    store.create_once_json(store.root / "session-start.json", boundary)
    _validate_guard_boundary(boundary, parameters)


def _observe_python(
    query: RuntimeQuery,
    cell: BenchmarkCell,
    storage: StorageContext,
    identity: JsonObject,
    deadline: int,
) -> None:
    store = storage.store
    argv, _outputs, _locks = runtime_outputs(query.root, query.engine_id)
    if Path(argv[0]) != query.interpreter:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "selected interpreter changed during query")
    descriptor = os.open(
        Path(argv[0]).resolve(strict=True), os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW
    )
    try:
        with WorkerClient.for_route(
            descriptor,
            str(require_object(identity["executable"], "host")["sha256"]),
            storage.directory,
            LaunchBinding(query.engine_id, tuple(argv), query.environment),
        ) as worker:
            storage = StorageContext(store, store.root)
            execute_untimed_forward_probe(query, storage, cell, worker, deadline)
            producer = python_forward_producer(
                query.root, store.root, cell.requested_execution, identity
            )
            verify_runtime_producer(identity, producer)
            binding = _observation_capability_binding(
                query.root, identity, producer, retain_in=store
            )
            result = probe_route(storage, cell, worker, binding)
            _require_implemented(result)
            if query.engine_id == PYTORCH_ENGINE_ID:
                guard = import_module("..runtime.pytorch_fp32_replay", __package__)
                live = guard.UntimedForwards(
                    store, worker, cell.effective_preparation_timeout_seconds, deadline
                )
                guard.check_public_forwards(
                    query.root, store.root, cell.requested_execution, identity, live
                )
    finally:
        os.close(descriptor)


def _observation_capability_binding(
    root: Path, identity: JsonObject, producer: JsonValue, *, retain_in: FileStore | None = None
) -> JsonObject:
    """The startup probe and its replay must bind the same producer and comparison registry."""
    binding: JsonObject = {
        "producer_identity_sha256": sha256_bytes(
            canonical_json_bytes(require_object(producer, "public producer"))
        )
    }
    if identity["engine_id"] != PYTORCH_ENGINE_ID:
        return binding
    path = COMPARISON_LAYOUT_PATH
    if path not in require_array(identity.get("source_input_paths"), "observed source inputs"):
        raise BenchmarkError(
            "BENCH_ENGINE_SOURCE", "comparison layout is outside the observed source"
        )
    try:
        payload = input_tree_file(
            root, require_string(identity.get("source_tree"), "observed source tree"), path
        )
    except BenchmarkSourceError as error:
        raise BenchmarkError(
            "BENCH_ENGINE_SOURCE", "comparison layout missing from observed source tree"
        ) from error
    if retain_in is not None:
        destination = Path("route-inputs") / path
        retain_in.create_directory(destination.parent)
        retain_in.create_once_bytes(retain_in.root / destination, payload)
    binding["layout"] = {"path": path, "sha256": sha256_bytes(payload)}
    return binding


def _require_resident(directory: Path, execution: JsonObject, binding: JsonObject) -> None:
    result = verify_route_probe(directory, execution, binding, inference=True)
    _require_implemented(result)


def _require_implemented(result: JsonObject | None) -> None:
    if result is None or result.get("status") != "implemented":
        raise BenchmarkError("BENCH_RUNTIME_UNAVAILABLE", "observed route lacks resident forward")


def authenticate_runtime_observation(
    root: Path,
    settings: SessionSettings,
    path: Path | None,
    base: dict[str, str],
    *,
    standalone_cpu: bool = False,
) -> JsonObject:
    """Re-read public evidence and current source/host/lock bytes, without launching a process."""
    try:
        return _authenticate_runtime_observation(
            root, settings, path, base, standalone_cpu=standalone_cpu
        )
    except (KeyError, TypeError, ValueError) as error:
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "retained runtime observation is malformed"
        ) from error


def _resolved_observation_path(root: Path, path: Path | None) -> Path:
    if path is None:
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY",
            "--runtime-observation is required; run observe-session-runtime first",
        )
    candidate = root / path
    resolved = candidate.resolve(strict=True)
    if (
        candidate.absolute() != resolved
        or not resolved.is_relative_to(root)
        or resolved.name != "runtime-identity.json"
    ):
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY",
            "runtime observation must be a retained runtime-identity.json inside the repository",
        )
    return resolved


def _load_observed_fitness_overrides(directory: Path, settings: SessionSettings) -> JsonObject:
    observed_overrides: dict[str, str] = {}
    extra: JsonObject = {}
    if (overrides_path := directory / FITNESS_OVERRIDES_ARTIFACT).is_file():
        record = load_json(overrides_path, "fitness overrides", canonical=True)
        require_exact_fields(
            record, frozenset({"schema", FITNESS_OVERRIDES_FIELD}), "fitness overrides"
        )
        if record.get("schema") != FITNESS_OVERRIDES_SCHEMA or not (
            raw_overrides := require_object(record[FITNESS_OVERRIDES_FIELD], "fitness overrides")
        ):
            raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "runtime fitness overrides are invalid")
        observed_overrides = parse_fitness_override_mapping(raw_overrides)
        extra[FITNESS_OVERRIDES_FIELD] = cast(JsonObject, observed_overrides)
    parameters = _with_fitness_overrides(
        require_object(settings.document["measurement_parameters"], "parameters"),
        observed_overrides,
    )
    if (session_start_path := directory / "session-start.json").is_file():
        _validate_guard_boundary(
            load_json(session_start_path, "retained session start", canonical=True),
            parameters,
        )
    return extra


def _authenticate_runtime_observation(
    root: Path,
    settings: SessionSettings,
    path: Path | None,
    base: dict[str, str],
    *,
    standalone_cpu: bool = False,
) -> JsonObject:
    require_runtime_route(settings.execution)
    resolved = _resolved_observation_path(root, path)
    identity = load_json(resolved, "retained runtime observation", canonical=True)
    directory = resolved.parent
    source = source_identity(root, engine_id=settings.engine_id, standalone_cpu=standalone_cpu)
    if load_json(directory / "source.json", "observed source", canonical=True) != source:
        raise BenchmarkError(
            "BENCH_ENGINE_SOURCE", "runtime observation source differs from this checkout"
        )
    argv, outputs, locks = runtime_outputs(root, settings.engine_id)
    child = runtime_environment(root, settings.execution, base)
    environment = bound_source_environment(child, source)
    binding: JsonObject = {
        **source,
        "repository_root": str(root),
        "engine_id": settings.engine_id,
        "requested_execution": settings.execution,
        "argv": cast(list[JsonValue], argv),
        "environment": cast(JsonObject, environment),
    }
    if has_registered_runtime(settings.engine_id):
        producer = require_object(identity["producer"], "public producer")
        query = RuntimeQuery(
            root, Path(argv[0]), settings.engine_id, environment, execution=settings.execution
        )
        actual = capture_registered_runtime(query, producer, source)
        verify_runtime_identity(identity, actual)
        binding["producer_identity_sha256"] = sha256_bytes(canonical_json_bytes(producer))
        verify_registered_probe(directory, binding, identity, authenticate_live_files=True)
    else:
        facts = parse_json_bytes(
            read_regular_file(directory / "runtime-query/stdout"), "retained runtime facts"
        )
        producer, packages = interpreted_producer_from_facts(
            root, settings.engine_id, source, facts
        )
        actual = capture_runtime_identity(
            root, Path(argv[0]), producer, packages, expected_engine_id=settings.engine_id
        )
        verify_runtime_identity(identity, actual)
        verify_runtime_query_receipt(directory / "runtime-query", binding, identity)
        forward = python_forward_producer(root, directory, settings.execution, identity)
        verify_runtime_producer(identity, forward)
    _require_resident(
        directory, settings.execution, _observation_capability_binding(root, identity, producer)
    )
    if settings.engine_id == PYTORCH_ENGINE_ID:
        guard = import_module("..runtime.pytorch_fp32_replay", __package__)
        guard.check_public_forwards(root, directory, settings.execution, identity)
    files = sorted(directory.rglob("*"))
    if any(item.is_symlink() for item in files):
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "runtime observation traverses a symlink")
    references = [file_record(root, item) for item in files if item.is_file()]
    extra = _load_observed_fitness_overrides(directory, settings)
    return {
        "identity": identity,
        "environment": cast(JsonObject, child),
        "reference": file_record(root, resolved),
        "inputs": cast(list[JsonValue], [*locks, *references]),
        "argv": cast(list[JsonValue], argv),
        "build_outputs": cast(list[JsonValue], outputs),
        "producer_identity_sha256": sha256_bytes(canonical_json_bytes(producer)),
        **extra,
    }
