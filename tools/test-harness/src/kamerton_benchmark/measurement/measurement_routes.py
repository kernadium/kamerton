# source-exception: rules=SOURCE_MODULE_SIZE; reason=Joined route authority; owner=Python harness
"""Actual registered builds, pinned launch closures and accepted-route baseline inputs."""

from __future__ import annotations

import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import cast

from kamerton_smoke.envelope import load_engine_rows

from ..comparison.identity import PYTORCH_ENGINE_ID, UNRANKED_STATUS
from ..comparison.route_authority import comparison_layout_route, measurement_engine_status
from ..compiler_inputs.cpp import compiler_receipt_reference
from ..compiler_inputs.rust import CompilerInputContext, verified_native_producer
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    descriptor_identity,
    load_json,
    parse_json_bytes,
    read_regular_file,
    require_array,
    require_exact_fields,
    require_object,
    require_string,
    sha256_bytes,
)
from ..machine.measurement_fitness import physical_target
from ..models import BenchmarkCell
from ..preview.comparison_anchors import COMPARISON_ANCHORS_PATH
from ..publication.same_computation import (
    PHASE_VARIABLE,
    SAME_COMPUTATION_FIELDS,
    child_affinity,
    create_declared_roots,
    declared_tuning_fill_environment,
    declared_tuning_roots,
    engine_environment,
    recorded_engine_environment,
    roots_declaration_sha256,
    same_computation,
    verify_same_computation,
)
from ..publication.tuning_phase import refuse_tuning_fill, require_launch_phase
from ..runtime import runtime_identity
from ..runtime.interpreted_runtime import (
    has_interpreted_admission,
    interpreted_build_configuration,
    query_runtime_identity,
    retained_runtime_identity,
    verify_interpreted_binding,
    verify_interpreted_registry,
    verify_retained_registered_runtime,
    verify_runtime_identity,
)
from ..runtime.pytorch_fp32_guard import (
    PyTorchTimingRoute,
    require_pytorch_fp32_timing_admission,
)
from ..runtime.registered_output_staging import STAGING_ROLE, verify_output_staging
from ..runtime.registered_runtime import (
    RegisteredLauncher,
    bound_shell_identity,
    has_registered_runtime,
    registered_runtime_source_paths,
    require_registered_probe,
    verify_registered_runtime_binding,
)
from ..runtime.registered_runtime_probe import query_cpp_producer
from ..runtime.route_inputs import (
    BINARY_REPLAY_SCOPE,
    authenticated_reference,
    cpp_build_intent,
    make_cpp_build_intent,
    qualification_artifacts,
    verify_cpp_build_intent,
    verify_reference_identity,
)
from ..runtime.route_inputs import closed_environment as _closed_environment
from ..runtime.runtime_identity import RuntimeQuery
from ..runtime.source_binding import (
    bound_source_environment,
    compiler_runtime_inputs,
    source_projection,
)
from ..runtime.standalone_cpu_build import (
    ROCM_REQUIRED_ENGINES,
    STANDALONE_CPU_BUILD_FIELD,
    require_rocm_preflight,
    require_rocm_preflight_without_standalone,
    standalone_cpu_flag,
    verify_standalone_cpu_flag_allowed,
)
from ..storage.store import FileStore
from ..supervision.worker import LaunchBinding, WorkerClient, launch_prefix
from .measurement_build import (
    BuildRunOptions,
    build_configuration,
    native_builds_match,
    registered_build_commands,
)
from .measurement_build import registered_build as _registered_build
from .measurement_scenario_inputs import qualification_scenario_inputs, scenario_references

_FIELDS = frozenset(
    {
        "argv",
        "environment",
        "runtime_inputs",
        "build_outputs",
        "producer_identity_sha256",
        "qualification",
        "gpu_device_path",
    }
)
_LAYOUTS = {
    "cpp": "cpp",
    "dotnet": "dotnet",
    "julia": "julia",
    "python": "python",
    "rust": "rust",
    "mojo": "mojo",
}
_GRAPH_SOURCE_COUNT = 3


@dataclass(frozen=True, slots=True)
class MeasurementRoute:
    executable_fd: int
    executable_sha256: str
    argv: tuple[str, ...]
    environment: dict[str, str]
    binding: JsonObject

    def open_worker(self, directory: Path, engine_id: str) -> WorkerClient:
        """Launch only the executable and environment authenticated for this route."""
        configuration = require_object(self.binding["build_configuration"], "build configuration")
        return WorkerClient.for_route(
            self.executable_fd,
            self.executable_sha256,
            directory,
            LaunchBinding(
                engine_id=engine_id,
                prefix=self.argv,
                environment=self.environment,
                shell_identity=bound_shell_identity(configuration),
            ),
        )


@dataclass(frozen=True, slots=True)
class MeasurementRouteStorage:
    """Carry one campaign's prior native result through the existing store boundary."""

    store: FileStore
    build_origin: tuple[Path, JsonObject, str] | None = None
    campaign_id: str | None = None


@dataclass(frozen=True, slots=True)
class _NativeBuildReuseQuery:
    root: Path
    cell: BenchmarkCell
    declaration: JsonObject
    source: JsonObject
    layout: JsonObject
    route: JsonObject
    environment: dict[str, str]
    prefix: tuple[str, ...]
    runtime: list[JsonValue]
    intent: JsonObject | None
    measured: bool
    build_timeout: int
    build_origin: tuple[Path, JsonObject, str] | None
    campaign_id: str | None
    storage_owner: FileStore | None


def _layout_row(root: Path, cell: BenchmarkCell) -> tuple[JsonObject, JsonObject]:
    family = cell.engine_id.split("_", 1)[0]
    if family not in _LAYOUTS:
        raise BenchmarkError("BENCH_ENGINE_LAYOUT", "registered family layout is unavailable")
    path = f"spec/{_LAYOUTS[family]}-package-layout.json"
    layout = load_json(root / path, "actual family layout")
    identity: JsonObject = {"path": path, "sha256": sha256_bytes(read_regular_file(root / path))}
    if cell.engine_id == PYTORCH_ENGINE_ID:
        return comparison_layout_route(root, layout, cell.requested_execution), identity
    rows = [
        require_object(value, "layout engine")
        for value in require_array(layout.get("engines"), "engines")
    ]
    selected = [row for row in rows if row.get("engine_id") == cell.engine_id]
    if len(selected) != 1:
        raise BenchmarkError("BENCH_ENGINE_LAYOUT", "exact family engine row missing or ambiguous")
    return selected[0], identity


def _route_declaration(
    root: Path, cell: BenchmarkCell, source: JsonObject
) -> tuple[JsonValue, JsonObject, JsonObject | None]:
    """Authenticate registry membership and literal or explicit native-intent authority."""
    try:
        rows = load_engine_rows(root / "spec/engines.json", repository_root=root)
    except (ValueError, KeyError, TypeError) as error:
        raise BenchmarkError("BENCH_ENGINE_REGISTRY", "engine registry is malformed") from error
    status = measurement_engine_status(rows, cell.engine_id)
    declaration = require_object(cell.route_binding, "explicit actual route binding")
    intent = cpp_build_intent(declaration, cell.engine_id, cell.operation, cell.phase_id)
    if intent is None:
        fields = (
            _FIELDS | {STANDALONE_CPU_BUILD_FIELD}
            if STANDALONE_CPU_BUILD_FIELD in declaration
            else _FIELDS
        )
        require_exact_fields(declaration, fields, "actual route binding")
        standalone_cpu_flag(declaration)
    else:
        verify_cpp_build_intent(
            declaration,
            make_cpp_build_intent(
                root, cell.engine_id, source, registered_build_commands(root, cell.engine_id)
            ),
            producer_root=root,
        )
    return status, declaration, intent


def _postbuild_outputs(
    root: Path,
    cell: BenchmarkCell,
    declaration: JsonObject,
    source: JsonObject,
    intent: JsonObject | None,
) -> tuple[list[JsonValue], list[JsonValue], list[JsonValue]]:
    """Resolve new native artifacts only for intent; recheck literal declarations exactly."""
    standalone_cpu = standalone_cpu_flag(declaration)
    if intent is not None:
        return (
            runtime_input_references(
                root,
                cell.engine_id,
                [],
                execution=cell.requested_execution,
                standalone_cpu=standalone_cpu,
            ),
            [],
            [],
        )
    runtime = runtime_input_closure(
        root,
        cell.engine_id,
        declaration["runtime_inputs"],
        execution=cell.requested_execution,
        standalone_cpu=standalone_cpu,
    )
    outputs = require_array(
        declaration["build_outputs"],
        "explicit interpreted build absence"
        if has_interpreted_admission(cell.engine_id)
        else "build outputs",
    )
    return runtime, outputs, verify_output_staging(root, declaration, source, live=True)


def _require_executable_output(
    root: Path,
    executable: Path,
    digest: str,
    outputs: list[JsonValue],
    staged_outputs: list[JsonValue],
) -> None:
    if not any(
        require_object(value, "build output")["sha256"] == digest
        and (root / str(require_object(value, "build output")["path"])).resolve()
        == executable.resolve()
        for value in [
            *outputs,
            *(require_object(value, "staged output")["staged_output"] for value in staged_outputs),
        ]
    ):
        raise BenchmarkError(
            "BENCH_ENGINE_EXECUTABLE", "launch executable is not an authenticated build output"
        )


def _bind_cpp_producer(
    query: RuntimeQuery, cell: BenchmarkCell, descriptor: int, binding: JsonObject
) -> None:
    """Observe the held image's actual producer, then reject concurrent receipt/image changes."""
    binding["producer_identity_sha256"] = query_cpp_producer(
        query, cell, descriptor, binding, compiler_receipt_reference(query.root, cell.engine_id)
    )
    runtime_input_closure(
        query.root, cell.engine_id, binding["runtime_inputs"], execution=cell.requested_execution
    )
    output = require_object(require_array(binding["build_outputs"], "native outputs")[0], "output")
    verify_reference_identity(query.root, output)
    if descriptor_identity(descriptor) != (
        binding["executable_byte_count"],
        binding["executable_sha256"],
    ):
        raise BenchmarkError(
            "BENCH_ENGINE_EXECUTABLE", "native image changed during producer probe"
        )


@dataclass(frozen=True, slots=True)
class _RouteBuildOptions:
    measured: bool
    timeout_seconds: int
    reuse_native_build: bool = False
    standalone_cpu: bool = False


def validated_cell_standalone_cpu(root: Path, cell: BenchmarkCell) -> bool:
    """Return the cell's validated standalone_cpu_build mode before job identity lookup."""
    if cell.route_binding is None:
        return False
    declaration = require_object(cell.route_binding, "explicit actual route binding")
    if not standalone_cpu_flag(declaration):
        return False
    row, _layout = _layout_row(root, cell)
    route = _route_identity(row, cell)
    return verify_standalone_cpu_flag_allowed(
        root, cell.engine_id, cell.requested_execution, declaration, route=route
    )


def preflight_route_rocm(
    root: Path, cell: BenchmarkCell, *, standalone_supported: bool = True
) -> None:
    """Check ordinary-route ROCm SDK prerequisites before any measurement clock starts."""
    if cell.engine_id not in ROCM_REQUIRED_ENGINES or not isinstance(cell.route_binding, dict):
        return
    if standalone_cpu_flag(cell.route_binding):
        return
    environment_value = cell.route_binding.get("environment")
    if not isinstance(environment_value, dict):
        return
    row, _layout = _layout_row(root, cell)
    route = _route_identity(row, cell)
    preflight = (
        require_rocm_preflight
        if standalone_supported
        else require_rocm_preflight_without_standalone
    )
    preflight(
        root,
        cell.engine_id,
        cell.requested_execution,
        route=route,
        environment=_closed_environment(environment_value),
    )


def _prepare_route_environment(
    root: Path,
    cell: BenchmarkCell,
    declaration: JsonObject,
    source: JsonObject,
    route: JsonObject,
) -> tuple[dict[str, str], bool]:
    standalone_cpu = verify_standalone_cpu_flag_allowed(
        root, cell.engine_id, cell.requested_execution, declaration, route=route
    )
    environment_value = require_object(declaration["environment"], "explicit closed environment")
    environment = bound_source_environment(_closed_environment(environment_value), source)
    require_xla_preallocation_disabled(cell.requested_execution, environment, route=route)
    return environment, standalone_cpu


# source-exception: rules=SOURCE_FUNCTION_SIZE; reason=Build binding; owner=Python harness
def prepare_measurement_route(
    root: Path,
    cell: BenchmarkCell,
    log_root: Path,
    *,
    measured: bool,
    storage_owner: FileStore | MeasurementRouteStorage | None = None,
) -> MeasurementRoute:
    """Build with caller-owned supervision; never promote a preview into a baseline."""
    build_timeout = cell.effective_build_timeout_seconds
    prep_timeout = cell.effective_preparation_timeout_seconds
    standalone_cpu = standalone_cpu_flag(
        require_object(cell.route_binding, "explicit actual route binding")
    )
    source = runtime_identity.source_identity(
        root, engine_id=cell.engine_id, standalone_cpu=standalone_cpu
    )
    engine_status, declaration, intent = _route_declaration(root, cell, source)
    row, layout = _layout_row(root, cell)
    route = _route_identity(row, cell)
    environment, standalone_cpu = _prepare_route_environment(root, cell, declaration, source, route)
    runtime = (
        []
        if intent is not None
        else runtime_input_closure(
            root,
            cell.engine_id,
            declaration["runtime_inputs"],
            execution=cell.requested_execution,
            standalone_cpu=standalone_cpu,
        )
    )
    qualification = qualification_references(root, declaration["qualification"])
    scenario_inputs = qualification_scenario_inputs(root, cell, qualification)
    prefix = launch_prefix(declaration["argv"])
    validate_gpu_path(cell.requested_execution, declaration["gpu_device_path"], route=route)
    require_pytorch_fp32_timing_admission(
        root,
        PyTorchTimingRoute(cell.requested_execution, runtime, source),
        suite_root=root,
        measured=measured,
    )
    interpreted = has_interpreted_admission(cell.engine_id)
    store, build_origin, campaign_id = _route_storage_inputs(storage_owner)
    _verify_prebuild_deployment(root, declaration, source)
    reuse_reference = _eligible_build_origin(
        _NativeBuildReuseQuery(
            root,
            cell,
            declaration,
            source,
            layout,
            route,
            environment,
            prefix,
            runtime,
            intent,
            measured,
            build_timeout,
            build_origin,
            campaign_id,
            store,
        )
    )
    configuration, build, actual_runtime = _execute_route_build(
        RuntimeQuery(
            root,
            Path(prefix[0]),
            cell.engine_id,
            environment,
            log_root / "runtime",
            execution=cell.requested_execution if has_registered_runtime(cell.engine_id) else None,
            training_profile=cell.training_profile,
            storage_owner=store,
            timeout_seconds=prep_timeout,
        ),
        runtime,
        _RouteBuildOptions(
            measured=measured,
            timeout_seconds=build_timeout,
            reuse_native_build=reuse_reference is not None,
            standalone_cpu=standalone_cpu,
        ),
    )
    if actual_runtime is not None and not interpreted:
        prefix = (str(Path(prefix[0]).resolve(strict=True)), *prefix[1:])
    rechecked_source = runtime_identity.source_identity(
        root, engine_id=cell.engine_id, standalone_cpu=standalone_cpu
    )
    if source != rechecked_source:
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "source changed during build")
    configuration.update(source)
    runtime, outputs, staged_outputs = _postbuild_outputs(root, cell, declaration, source, intent)
    executable = Path(prefix[0])
    if not executable.is_absolute():
        raise BenchmarkError("BENCH_ENGINE_EXECUTABLE", "bound launch host must be absolute")
    # Python uses the logical argv path to locate pyvenv.cfg. Execute the held
    # authenticated physical inode, while retaining that separately bound argv.
    physical_executable = executable.resolve(strict=True) if interpreted else executable
    descriptor = os.open(physical_executable, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise BenchmarkError("BENCH_ENGINE_EXECUTABLE", "launch host is not a regular file")
        byte_count, digest = descriptor_identity(descriptor)
        if intent is not None:
            outputs = [{"path": intent["output_path"], "byte_count": byte_count, "sha256": digest}]
        if intent is None and actual_runtime is None:
            _require_executable_output(root, executable, digest, outputs, staged_outputs)
        launch_environment, launch_computation = _launch_same_computation(
            root, cell, ChildLaunch(environment, prefix, route, measured=measured), log_root
        )
        binding: JsonObject = {
            **source,
            "repository_root": str(root),
            "requested_execution": cell.requested_execution,
            "engine_id": cell.engine_id,
            "layout": layout,
            "route": route,
            "engine_registry_sha256": sha256_bytes(read_regular_file(root / "spec/engines.json")),
            "quality_registry_sha256": sha256_bytes(
                read_regular_file(root / "spec/quality-gates.json")
            ),
            "build_commands": build,
            "build_timeout_seconds": build_timeout,
            "build_configuration": configuration,
            "runtime_inputs": runtime,
            "build_outputs": outputs,
            "binary_input_replay_scope": BINARY_REPLAY_SCOPE,
            "argv": list(prefix),
            "environment": cast(JsonObject, environment),
            "executable_byte_count": byte_count,
            "executable_sha256": digest,
            **(
                {"producer_identity_sha256": declaration["producer_identity_sha256"]}
                if intent is None
                else {}
            ),
            "qualification": qualification,
            "qualification_scenario_inputs": scenario_inputs,
            "training_profile": cell.training_profile,
            "prior_accepted_route_evidence_bound": False,
            "engine_status": engine_status,
            "gpu_device_path": declaration["gpu_device_path"],
            "registered_output_staging": staged_outputs,
            **({STANDALONE_CPU_BUILD_FIELD: True} if standalone_cpu else {}),
            **({"build_origin": reuse_reference} if reuse_reference is not None else {}),
            **({"build_campaign_id": campaign_id} if reuse_reference is not None else {}),
            **launch_computation,
        }
        if intent is not None:
            _bind_cpp_producer(
                RuntimeQuery(
                    root,
                    physical_executable,
                    cell.engine_id,
                    environment,
                    log_root / "native-producer",
                    execution=cell.requested_execution,
                    training_profile=cell.training_profile,
                    storage_owner=store,
                    timeout_seconds=prep_timeout,
                ),
                cell,
                descriptor,
                binding,
            )
        if actual_runtime is not None:
            _verify_runtime_binding(root, binding, actual_runtime)
        binding["prior_accepted_route_evidence_bound"] = accepted_route_evidence_bound(
            root, binding
        )
        return MeasurementRoute(descriptor, digest, prefix, launch_environment, binding)
    except BaseException:
        os.close(descriptor)
        raise


def require_xla_preallocation_disabled(
    execution: JsonObject, environment: Mapping[str, object], *, route: JsonObject | None = None
) -> None:
    """Require explicit recorded limits before an XLA GPU child can reserve device memory."""
    if execution.get("engine_id") not in {"python_jax", "julia"}:
        return
    if physical_target(execution, route) != "gpu":
        return
    names = ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_REACTANT_GPU_PREALLOCATE")
    if any(environment.get(name) != "false" for name in names):
        raise BenchmarkError(
            "BENCH_ROUTE_ENVIRONMENT",
            "XLA GPU measurement requires XLA_PYTHON_CLIENT_PREALLOCATE=false "
            "and XLA_REACTANT_GPU_PREALLOCATE=false in its explicit closed environment",
        )


def _verify_prebuild_deployment(root: Path, declaration: JsonObject, source: JsonObject) -> None:
    """Only deployed argv needs a pre-query check; cold ordinary builds still run first."""
    if any(
        require_object(value, "runtime input").get("role") == STAGING_ROLE
        for value in require_array(declaration["runtime_inputs"], "runtime")
    ):
        verify_output_staging(root, declaration, source, live=True)


def _bind_interpreted_runtime(query: RuntimeQuery, runtime_inputs: list[JsonValue]) -> JsonObject:
    verify_interpreted_registry(
        load_json(query.root / "spec/quality-gates.json", "quality registry"), query.engine_id
    )
    identity = retained_runtime_identity(query.root, runtime_inputs)
    verify_runtime_identity(identity, query_runtime_identity(query))
    return identity


def _execute_route_build(
    query: RuntimeQuery,
    runtime_inputs: list[JsonValue],
    options: _RouteBuildOptions,
) -> tuple[JsonObject, list[JsonValue], JsonObject | None]:
    """Keep actual application build receipts separate from external host authentication."""
    standalone_cpu = options.standalone_cpu
    if options.reuse_native_build and query.engine_id != "cpp_hip":
        raise BenchmarkError("BENCH_ENGINE_BUILD", "native build reuse is restricted to HIP")
    identity: JsonObject | None = None
    if has_interpreted_admission(query.engine_id):
        identity = _bind_interpreted_runtime(query, runtime_inputs)
        return interpreted_build_configuration(identity), [], identity
    if has_registered_runtime(query.engine_id):
        require_registered_probe(query)  # Refuse unavailable same-producer probes before any build.
        identity = verify_retained_registered_runtime(query, runtime_inputs)
    commands = registered_build_commands(query.root, query.engine_id, standalone_cpu=standalone_cpu)
    configuration = build_configuration(
        commands,
        measured=options.measured,
        producer=(
            verified_native_producer(
                query.root,
                query.engine_id,
                CompilerInputContext(standalone_cpu=standalone_cpu),
            )
            if query.engine_id.startswith("rust_")
            else None
        ),
        standalone_cpu=standalone_cpu,
    )
    if query.log_directory is None:
        raise BenchmarkError("BENCH_ENGINE_BUILD", "registered build log root is absent")
    if not options.reuse_native_build:
        commands = _registered_build(
            query.root,
            query.engine_id,
            query.environment,
            query.log_directory.parent,
            options=BuildRunOptions(options.timeout_seconds, standalone_cpu=standalone_cpu),
        )
    if has_registered_runtime(query.engine_id):
        assert identity is not None
        verify_runtime_identity(identity, query_runtime_identity(query))
        configuration["runtime_identity"] = identity
    return configuration, commands, identity


def _route_storage_inputs(
    storage_owner: FileStore | MeasurementRouteStorage | None,
) -> tuple[FileStore | None, tuple[Path, JsonObject, str] | None, str | None]:
    if isinstance(storage_owner, MeasurementRouteStorage):
        return storage_owner.store, storage_owner.build_origin, storage_owner.campaign_id
    return storage_owner, None, None


def _eligible_build_origin(
    query: _NativeBuildReuseQuery,
) -> JsonObject | None:
    """Reuse only a complete, immutable HIP build from this exact campaign."""
    origin = query.build_origin
    campaign_id = None if origin is None else origin[2]
    if (
        origin is None
        or query.storage_owner is None
        or query.campaign_id is None
        or query.cell.engine_id != "cpp_hip"
        or campaign_id != query.campaign_id
    ):
        return None
    origin_bundle, origin_binding, _origin_campaign = origin
    try:
        verifier = import_module("kamerton_benchmark.results.verify")
        identity = verifier.verify_result_bundle(origin_bundle)
    except BenchmarkError, OSError, ValueError:
        return None
    if (
        identity.get("campaign_id") != campaign_id
        or identity.get("cell_id") == query.cell.cell_id
        or "build_origin" in origin_binding
    ):
        return None
    commands = registered_build_commands(query.root, query.cell.engine_id)
    configuration = build_configuration(commands, measured=query.measured)
    configuration.update(query.source)
    current_runtime = (
        runtime_input_references(
            query.root,
            query.cell.engine_id,
            [],
            execution=query.cell.requested_execution,
        )
        if query.intent is not None
        else query.runtime
    )
    try:
        outputs, executable_bytes, executable_sha = _native_build_output_identity(query)
    except BenchmarkError, OSError:
        return None
    current: JsonObject = {
        **query.source,
        "engine_id": query.cell.engine_id,
        "repository_root": str(query.root),
        "layout": query.layout,
        "route": query.route,
        "engine_registry_sha256": sha256_bytes(read_regular_file(query.root / "spec/engines.json")),
        "quality_registry_sha256": sha256_bytes(
            read_regular_file(query.root / "spec/quality-gates.json")
        ),
        "build_commands": commands,
        "build_configuration": configuration,
        "runtime_inputs": current_runtime,
        "build_outputs": outputs,
        "argv": list(query.prefix),
        "environment": cast(JsonObject, query.environment),
        "executable_byte_count": executable_bytes,
        "executable_sha256": executable_sha,
        "build_timeout_seconds": query.build_timeout,
    }
    if not native_builds_match(origin_binding, current):
        return None
    relative = origin_bundle.relative_to(query.storage_owner.root).as_posix()
    return {
        "bundle_path": relative,
        "binding_sha256": sha256_bytes(canonical_json_bytes(origin_binding)),
        "campaign_id": campaign_id,
        "cell_id": identity["cell_id"],
        "job_id": identity["job_id"],
        "result_identity": identity["result_identity"],
    }


def _native_build_output_identity(
    query: _NativeBuildReuseQuery,
) -> tuple[list[JsonValue], int, str]:
    """Read the live executable and, for native intent, the selected build output."""
    if query.intent is None:
        outputs = require_array(query.declaration["build_outputs"], "declared build outputs")
    else:
        output = query.root / str(query.intent["output_path"])
        count, digest = _live_binary_identity(output)
        outputs = [{"path": query.intent["output_path"], "byte_count": count, "sha256": digest}]
    executable_bytes, executable_sha = _live_binary_identity(Path(query.prefix[0]))
    return outputs, executable_bytes, executable_sha


def _live_binary_identity(path: Path) -> tuple[int, str]:
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        return descriptor_identity(descriptor)
    finally:
        os.close(descriptor)


def _verify_runtime_binding(root: Path, binding: JsonObject, identity: JsonObject) -> None:
    if identity.get("kind") == "interpreted_runtime":
        verify_interpreted_binding(binding, identity)
    else:
        verify_registered_runtime_binding(root, binding, identity)


def runtime_input_closure(
    root: Path,
    engine_id: str,
    value: JsonValue,
    *,
    execution: JsonObject | None = None,
    standalone_cpu: bool = False,
) -> list[JsonValue]:
    return runtime_input_references(
        root,
        engine_id,
        _input_closure(root, value),
        execution=execution,
        standalone_cpu=standalone_cpu,
    )


def runtime_input_references(
    root: Path,
    engine_id: str,
    value: JsonValue,
    *,
    execution: JsonObject | None = None,
    standalone_cpu: bool = False,
) -> list[JsonValue]:
    """Use one owned identity closure for live binding and retained reconstruction.

    Replay authenticates captured payloads separately; omitted binary contents are
    never re-opened here. Neither the caller's list nor its reference objects escape.
    """
    runtime: list[JsonValue] = [
        require_object(row, "runtime input").copy()
        for row in require_array(value, "runtime inputs")
    ]
    for compiler_reference in compiler_runtime_inputs(
        root, engine_id, standalone_cpu=standalone_cpu
    ):
        _append_runtime_reference(runtime, require_object(compiler_reference, "compiler proof"))
    paths: tuple[str, ...] = ()
    if engine_id == PYTORCH_ENGINE_ID:
        paths = (str(COMPARISON_ANCHORS_PATH),)
    elif has_registered_runtime(engine_id):
        paths = (
            RegisteredLauncher.read(root, engine_id).template,
            *registered_runtime_source_paths(root, engine_id, execution),
        )
    for path in paths:
        source_path = root / path
        if source_path.resolve() != source_path.absolute():
            raise BenchmarkError("BENCH_ROUTE_INPUT", "runtime source traverses a symlink")
        payload = read_regular_file(source_path)
        reference: JsonObject = {
            "path": path,
            "byte_count": len(payload),
            "sha256": sha256_bytes(payload),
        }
        _append_runtime_reference(runtime, reference)
    return runtime


def _append_runtime_reference(runtime: list[JsonValue], reference: JsonObject) -> None:
    matches = [
        require_object(row, "input")
        for row in runtime
        if require_object(row, "input")["path"] == reference["path"]
    ]
    if len(matches) > 1 or (matches and matches[0] != reference):
        raise BenchmarkError(
            "BENCH_ROUTE_INPUT", "derived runtime source identity differs or repeats"
        )
    if not matches:
        runtime.append(reference)


def _input_closure(root: Path, value: JsonValue) -> list[JsonValue]:
    rows = require_array(value, "actual route input closure")
    if not rows:
        raise BenchmarkError("BENCH_ROUTE_INPUT", "actual route input closure cannot be empty")
    for row in rows:
        verify_reference_identity(root, require_object(row, "route input"))
    return [require_object(row, "route input").copy() for row in rows]


def _route_identity(row: JsonObject, cell: BenchmarkCell) -> JsonObject:
    candidates = (
        [
            require_object(value, "layout route")
            for value in require_array(row["routes"], "actual layout routes")
        ]
        if "routes" in row
        else [row]
    )
    fields = ("backend_id", "provider_id", "device_id", "target_id")
    native_julia = has_registered_runtime(cell.engine_id) and (
        cell.requested_execution["target_id"] == "native"
    )
    selected = [
        candidate
        for candidate in candidates
        if all(
            field not in candidate
            or candidate[field] == cell.requested_execution[field]
            or (native_julia and field == "target_id")
            for field in fields
        )
    ]
    if len(selected) != 1:
        raise BenchmarkError("BENCH_ROUTE_IDENTITY", "requested route is absent or ambiguous")
    route = selected[0]
    physical_target(cell.requested_execution, route)
    configurations = route.get("configuration_ids")
    if configurations is not None and cell.requested_execution[
        "configuration_id"
    ] not in require_array(configurations, "configurations"):
        raise BenchmarkError(
            "BENCH_ROUTE_IDENTITY", "configuration is not admitted by actual layout"
        )
    return route


def qualification_references(root: Path, value: JsonValue) -> JsonObject | None:
    """Bind existing reviewed artifacts verbatim; define no universal receipt."""
    if value is None:
        return None
    locator = require_object(value, "qualification locator")
    opaque = frozenset(
        {"claimed_role_verdicts", "two_run_repeat", "full_acceptance", "ready_landing"}
    )
    bound = frozenset(
        {
            "claimed_role_verdicts",
            "two_run_repeat",
            "full_acceptance",
            "ready_copy",
            "landing_record",
            "engine_id",
            "execution_settings_sha256",
            "tuning_choices_sha256",
            "route",
            "source_commit",
            "source_tree",
            "executable_sha256",
            "claimed_roles",
            "claimed_role_set_sha256",
            "roster_id",
            "phase_id",
            "case_manifest_sha256",
            "claimed_operations",
        }
    )
    require_exact_fields(
        locator, opaque if "ready_landing" in locator else bound, "qualification locator"
    )
    if not require_array(locator["claimed_role_verdicts"], "role verdicts"):
        raise BenchmarkError("BENCH_BASELINE_ADMISSION", "no claimed-role verdicts")
    for reference in qualification_artifacts(locator):
        authenticated_reference(root, require_object(reference, "qualification artifact"))
    return locator


_QUALIFICATION_BINDINGS = (
    "engine_id",
    "route",
    "source_commit",
    "source_tree",
    "executable_sha256",
    *SAME_COMPUTATION_FIELDS,
)
_SCENARIO_BINDINGS = ("roster_id", "phase_id", "case_manifest_sha256", "claimed_operations")


def accepted_route_evidence_bound(root: Path, binding: JsonObject) -> bool:
    """Bind landed scenario evidence independently of whole-engine status."""
    qualification = binding["qualification"]
    if qualification is None:
        return False
    if binding.get("engine_status") == UNRANKED_STATUS:
        raise BenchmarkError(
            "BENCH_BASELINE_ADMISSION", "a comparison cannot claim a ranked baseline"
        )
    locator = require_object(qualification, "qualification locator")
    if "ready_landing" in locator:
        raise BenchmarkError("BENCH_BASELINE_UNBOUND", "opaque bytes are not semantic acceptance")
    _verify_qualification_identity(locator, binding)
    roles = _qualification_roles(locator)
    references = qualification_artifacts(locator)
    _verify_distinct_evidence(references)
    documents = [
        parse_json_bytes(
            authenticated_reference(root, require_object(value, "artifact")), "qualification record"
        )
        for value in references
    ]
    _verify_qualification_record_bindings(documents, locator)
    configuration = require_object(binding.get("build_configuration", {}), "build configuration")
    if configuration.get("kind") == "interpreted_runtime":
        runtime = require_object(configuration["runtime_identity"], "runtime identity")
        verify_interpreted_binding(binding, runtime)
        if any(document.get("runtime_identity") != runtime for document in documents):
            raise BenchmarkError("BENCH_BASELINE_BINDING", "named record runtime tuple differs")
    verdict_count = len(require_array(locator["claimed_role_verdicts"], "verdicts"))
    _verify_role_verdicts(documents[:verdict_count], roles)
    _verify_scenario_claim(root, binding, locator, roles)
    repeat, acceptance, ready, landing = documents[verdict_count:]
    if (
        repeat.get("status"),
        repeat.get("run_count"),
        acceptance.get("status"),
        ready.get("verdict"),
        landing.get("status"),
    ) != ("PASS", 2, "PASS", "READY", "landed"):
        raise BenchmarkError(
            "BENCH_BASELINE_VERDICT", "repeat/full acceptance/READY/landing is not affirmative"
        )
    return True


def _verify_qualification_identity(locator: JsonObject, binding: JsonObject) -> None:
    if any(field not in binding for field in _QUALIFICATION_BINDINGS):
        raise BenchmarkError("BENCH_BASELINE_BINDING", "binding lacks same-computation fields")
    if any(locator[field] != binding[field] for field in _QUALIFICATION_BINDINGS):
        raise BenchmarkError(
            "BENCH_BASELINE_BINDING", "qualification engine/route/source/build differs"
        )


def _qualification_roles(locator: JsonObject) -> list[str]:
    roles = require_array(locator["claimed_roles"], "claimed role set")
    names = [require_string(value, "claimed role") for value in roles]
    if (
        not names
        or names != sorted(set(names))
        or sha256_bytes(canonical_json_bytes(roles)) != locator["claimed_role_set_sha256"]
    ):
        raise BenchmarkError("BENCH_BASELINE_ROLES", "claimed role set/digest differs")
    return names


def _verify_distinct_evidence(references: list[JsonValue]) -> None:
    paths = [
        require_string(require_object(value, "artifact")["path"], "artifact path")
        for value in references
    ]
    digests = [require_object(value, "artifact")["sha256"] for value in references]
    if len(paths) != len(set(paths)) or len(digests) != len(set(map(str, digests))):
        raise BenchmarkError(
            "BENCH_BASELINE_DISTINCT", "qualification evidence slots are not distinct"
        )


def _verify_qualification_record_bindings(documents: list[JsonObject], locator: JsonObject) -> None:
    for document in documents:
        if any(
            document.get(field) != locator[field]
            for field in (*_QUALIFICATION_BINDINGS, "claimed_role_set_sha256", *_SCENARIO_BINDINGS)
        ):
            raise BenchmarkError(
                "BENCH_BASELINE_BINDING", "named record lacks matching semantic bindings"
            )


def _verify_role_verdicts(verdicts: list[JsonObject], roles: list[str]) -> None:
    if sorted(
        require_string(document.get("role_id"), "verdict role") for document in verdicts
    ) != roles or any(document.get("verdict") != "PASS" for document in verdicts):
        raise BenchmarkError(
            "BENCH_BASELINE_ROLES", "claimed roles lack exact reference-judge PASS"
        )


def _verify_scenario_claim(
    root: Path, binding: JsonObject, locator: JsonObject, roles: list[str]
) -> None:
    references = require_array(binding["qualification_scenario_inputs"], "scenario inputs")
    if len(references) != _GRAPH_SOURCE_COUNT or references != scenario_references(
        root, require_object(references[0], "manifest"), locator
    ):
        raise BenchmarkError("BENCH_BASELINE_SCENARIO", "scenario source closure differs")
    profile = parse_json_bytes(
        authenticated_reference(root, require_object(binding["training_profile"], "profile")),
        "actual measured workload",
    )
    if profile["scenario_manifest"] != references[0]:
        raise BenchmarkError(
            "BENCH_BASELINE_SCENARIO", "qualification differs from actual workload"
        )
    manifest_bytes = authenticated_reference(root, require_object(references[0], "manifest"))
    identity = import_module("kamerton_canonical.runner.protocol.artifact_identity")
    manifest = identity.decode_case_manifest(
        manifest_bytes,
        expected_byte_count=len(manifest_bytes),
        expected_sha256=str(locator["case_manifest_sha256"]),
    )
    if (
        manifest.numeric_mode
        != require_object(binding["requested_execution"], "execution")["compute_dtype"]
    ):
        raise BenchmarkError("BENCH_BASELINE_SCENARIO", "qualification numeric mode differs")
    # These actual existing records qualify graph operations, never optimizer/train aliases.
    if locator["claimed_operations"] != ["backward-from-cache", "forward"]:
        raise BenchmarkError(
            "BENCH_BASELINE_OPERATIONS", "graph records do not verify optimizer/training operations"
        )
    expected: list[str] = []
    codec = import_module("kamerton_canonical.tensorpack")
    phase_codec = import_module("kamerton_canonical.diagnostics.tolerance_comparison_identity")
    try:
        phases = ("forward", "backward")
        for phase, reference in zip(phases, references[1:], strict=True):
            row = require_object(reference, "phase source")
            payload = authenticated_reference(root, row)
            records = codec.decode_tensorpack(
                payload,
                expected_sha256=str(row["sha256"]),
                resource_budget=codec.TensorPackResourceBudget(
                    maximum_file_byte_count=len(payload),
                    maximum_tensor_count=1024,
                    maximum_total_payload_byte_count=len(payload),
                ),
            )
            expected.extend(
                phase_codec.phase_comparison_id(record.name, phase=phase) for record in records
            )
    except codec.CanonicalReferenceError as error:
        raise BenchmarkError("BENCH_BASELINE_SCENARIO", "phase source is invalid") from error
    if roles != sorted(set(expected)):
        raise BenchmarkError("BENCH_BASELINE_ROLES", "claimed roles differ from actual scenario")


def reverify_measurement_route(
    root: Path,
    binding: JsonObject,
    *,
    log_directory: Path,
    storage_owner: FileStore | None = None,
    timeout_seconds: int = runtime_identity.DEFAULT_RUNTIME_PROBE_TIMEOUT_SECONDS,
) -> None:
    """Recheck the bound route after its completed run."""
    reverify_route_inputs(
        root,
        binding,
        log_directory=log_directory,
        storage_owner=storage_owner,
        timeout_seconds=timeout_seconds,
    )
    verify_bound_launch(root, binding, log_directory)


def reverify_route_inputs(
    root: Path,
    binding: JsonObject,
    *,
    log_directory: Path,
    storage_owner: FileStore | None = None,
    timeout_seconds: int = runtime_identity.DEFAULT_RUNTIME_PROBE_TIMEOUT_SECONDS,
) -> None:
    """Recheck the route's source, staging, inputs and runtime, probing it in ``log_directory``."""
    source = source_projection(binding)
    standalone_cpu = standalone_cpu_flag(binding)
    current_source = runtime_identity.source_identity(
        root, engine_id=str(binding["engine_id"]), standalone_cpu=standalone_cpu
    )
    if current_source != source:
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "source changed during ordinary execution")
    require_xla_preallocation_disabled(
        require_object(binding.get("requested_execution"), "execution"),
        _closed_environment(require_object(binding["environment"], "environment")),
        route=require_object(binding.get("route"), "route"),
    )
    verify_output_staging(root, binding, source, live=True)
    for value in require_array(binding["runtime_inputs"], "runtime inputs"):
        verify_reference_identity(root, require_object(value, "actual route input"))
    qualification_references(root, binding["qualification"])
    configuration = require_object(binding["build_configuration"], "build configuration")
    interpreted = configuration.get("kind") == "interpreted_runtime"
    if interpreted or "runtime_identity" in configuration:
        runtime = retained_runtime_identity(
            root, require_array(binding["runtime_inputs"], "runtime")
        )
        _verify_runtime_binding(root, binding, runtime)
        argv = require_array(binding["argv"], "runtime argv")
        environment = _closed_environment(require_object(binding["environment"], "environment"))
        query = RuntimeQuery(
            root,
            Path(require_string(argv[0], "interpreter")),
            require_string(binding["engine_id"], "engine"),
            environment,
            log_directory=log_directory,
            storage_owner=storage_owner,
            timeout_seconds=timeout_seconds,
            execution=None
            if interpreted
            else require_object(binding["requested_execution"], "execution"),
            training_profile=None
            if interpreted
            else require_object(binding["training_profile"], "profile"),
        )
        if not interpreted:
            verify_retained_registered_runtime(
                query, require_array(binding["runtime_inputs"], "runtime")
            )
        verify_runtime_identity(runtime, query_runtime_identity(query))


def verify_bound_launch(
    root: Path, binding: JsonObject, probe_directory: Path, *, run_completed: bool = True
) -> None:
    """Recheck the launch itself: the same computation, its route evidence and executable.

    ``run_completed`` is passed to the live same-computation check.
    """
    verify_live_same_computation(root, binding, probe_directory, run_completed=run_completed)
    accepted_route_evidence_bound(root, binding)
    executable = Path(require_string(require_array(binding["argv"], "argv")[0], "executable"))
    configuration = require_object(binding["build_configuration"], "build configuration")
    if configuration.get("kind") == "interpreted_runtime":
        executable = executable.resolve(strict=True)
    descriptor = os.open(executable, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        if descriptor_identity(descriptor) != (
            binding["executable_byte_count"],
            binding["executable_sha256"],
        ):
            raise BenchmarkError("BENCH_ENGINE_EXECUTABLE", "bound launch executable changed")
    finally:
        os.close(descriptor)


@dataclass(frozen=True, slots=True)
class ChildLaunch:
    """The declared child launch: its closed environment and argv, the authenticated layout
    route (which names Reactant's physical device behind its ``native`` wire target) and
    whether the run is timed."""

    environment: dict[str, str]
    argv: tuple[str, ...]
    route: JsonObject | None
    measured: bool


def _launch_same_computation(
    root: Path, cell: BenchmarkCell, launch: ChildLaunch, log_root: Path
) -> tuple[dict[str, str], JsonObject]:
    """The engine child's environment and its binding fields, computed at launch, inside the
    held lock, from the child's inputs.

    The declared environment stays the route's identity in the binding; the child additionally
    receives this harness's tuning store and phase when the route declares tuning roots, and the
    same-computation record carries both.
    """
    roots = declared_tuning_roots(root, cell.requested_execution)
    fill_variables = (
        ()
        if launch.measured
        else tuple(declared_tuning_fill_environment(root, cell.requested_execution))
    )
    child = engine_environment(launch.environment, roots, os.environ, fill_variables=fill_variables)
    # Only JAX and Reactant read the phase (publication/tuning_phase.py); an untimed launch
    # under tuning is the fill, refused as a result after its run.
    require_launch_phase(
        cell.requested_execution, launch.route, child.get(PHASE_VARIABLE), measured=launch.measured
    )
    create_declared_roots(roots, child)
    computation = same_computation(
        child,
        launch.argv,
        child_affinity(),
        _engine_reported_threads(log_root / "runtime"),
        roots,
    )
    return child, {
        "same_computation": computation,
        "execution_settings_sha256": computation["execution_settings_sha256"],
        "tuning_choices_sha256": computation["tuning_choices_sha256"],
        "tuning_choice_roots_sha256": roots_declaration_sha256(root),
    }


def _engine_reported_threads(directory: Path) -> JsonObject | None:
    """The BLAS setting the engine reported in its runtime probe; None when it reports none."""
    path = directory / "blas-setting.json"
    if not path.is_file():
        return None
    return load_json(path, "reported engine threads", canonical=True)


def verify_bound_same_computation(binding: JsonObject) -> JsonObject:
    """Replay check: recorded objects re-digest to the binding's two fields."""
    record = verify_same_computation(binding.get("same_computation"))
    if any(binding.get(field) != record[field] for field in SAME_COMPUTATION_FIELDS):
        raise BenchmarkError("BENCH_SAME_COMPUTATION", "binding fields differ from their record")
    return record


def verify_live_same_computation(
    root: Path, binding: JsonObject, probe_directory: Path, *, run_completed: bool = True
) -> None:
    """After the last pair: same CPU set and threads, and saved choices not rewritten.

    ``probe_directory`` is where this recheck's runtime probe recorded the engine's own
    thread report, if the route reports one. Changed execution settings are refused first as
    ``BENCH_SAME_COMPUTATION`` without writing a fill receipt. Otherwise, a completed untimed
    tuning fill retains its before and after manifests there and is refused as a result.
    Without a completed run (before the run, or after a segment that trained nothing or was
    refused part way) no fill is recorded: unchanged saved choices pass, and changed ones are
    refused as changed.
    """
    record = verify_bound_same_computation(binding)
    settings = require_object(record["execution_settings"], "execution settings")
    live = same_computation(
        recorded_engine_environment(
            _closed_environment(require_object(binding["environment"], "environment")), settings
        ),
        [require_string(value, "argv") for value in require_array(binding["argv"], "argv")],
        child_affinity(),
        _engine_reported_threads(probe_directory),
        declared_tuning_roots(root, require_object(binding["requested_execution"], "execution")),
    )
    if live["execution_settings"] != settings:
        raise BenchmarkError("BENCH_SAME_COMPUTATION", "execution settings changed during the run")
    if run_completed:
        refuse_tuning_fill(binding, record, live, probe_directory)
    if live["tuning_choices_sha256"] != record["tuning_choices_sha256"]:
        raise BenchmarkError(
            "BENCH_TUNING_CHOICES_CHANGED", "saved tuning choices changed during the run"
        )


def validate_gpu_path(
    execution: JsonObject, gpu_path: JsonValue, *, route: JsonObject | None = None
) -> None:
    target = physical_target(execution, route)
    if target == "gpu":
        path = Path(require_string(gpu_path, "explicit GPU sysfs path"))
        if (
            not path.is_absolute()
            or ".." in path.parts
            or not path.resolve().is_relative_to(Path("/sys"))
        ):
            raise BenchmarkError("BENCH_FITNESS_DEVICE", "GPU observation escapes sysfs")
    elif gpu_path is not None:
        raise BenchmarkError("BENCH_FITNESS_DEVICE", "CPU route must not bind a GPU device")
