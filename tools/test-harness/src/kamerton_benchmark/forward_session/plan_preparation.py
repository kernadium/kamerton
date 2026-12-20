"""Runnable forward-session plans from committed settings and this checkout's own build.

A committed settings file (benchmarks/plans/<route>-forward-session.json) holds the reviewed,
portable part of a plan: the route, the canonical workload case, the cell's resource hints, the
measurement settings with any stated change, and the decision digests. A runnable plan must also
bind this machine and this build: the built executable and its runtime inputs, the closed child
environment, the shared machine lock and the observed power profile. Those cannot be committed, so
this module combines both into create-once files below build/benchmark/plans/, in a folder named
by that complete binding: the settings, the engine source, the built files and this machine's lock,
power profile and child environment. Preparing an identical binding again reports the existing
folder; any difference gets its own folder. The harness's ordinary plan, queue and run commands
then use those files; nothing here builds, launches an engine or times work. The timed plan is
preflighted against the measurement history in the state root that will run it; the run command
repeats that check.

C++ fresh-build sessions pin source, registered recipe and output selector instead of a future
image/receipt hash. Each run resolves and retains its own exact native producer after the build;
the prepared intent files remain immutable and do not claim binary equivalence across runs.
"""

from __future__ import annotations

import importlib
import os
import shutil
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    descriptor_identity,
    load_json,
    parse_json_bytes,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
)
from ..machine.power_policy import observe_sensor
from ..measurement.fitness_plan_overrides import record_requested_overrides
from ..measurement.measurement_build import registered_build_commands
from ..measurement.measurement_routes import runtime_input_closure, validate_gpu_path
from ..measurement.measurement_work import StorageContext, preflight_measurement
from ..models import DIAGNOSTIC_WORKLOAD_SCHEMA, load_plan
from ..publication.same_computation import without_machine_local_settings
from ..runtime.route_inputs import authenticated_reference, make_cpp_build_intent
from ..runtime.runtime_identity import source_identity
from ..runtime.standalone_cpu_build import (
    STANDALONE_CPU_BUILD_FIELD,
    effective_standalone_cpu_build,
    require_rocm_preflight,
    standalone_cpu_flag,
)
from ..storage.artifacts import file_record
from ..storage.store import FileStore
from ..storage.stored_answers import answers_root, case_artifacts, retained_answer
from . import derive_correctness_plan_document
from .route_outputs import (
    built_outputs,
    dotnet_outputs,
    mojo_outputs,
    require_current_build,
    rust_outputs,
)
from .runtime_observation import authenticate_runtime_observation
from .runtime_routes import runtime_route, uses_runtime
from .settings import (
    SETTINGS_SCHEMA,
    SessionSettings,
    build_plan_document,
    load_session_settings,
)
from .time_budget import SESSION_FORWARD_SAFETY_BOUND

if TYPE_CHECKING:
    from .workload_profile import WorkloadProfile

__all__ = ["SETTINGS_SCHEMA", "SessionSettings", "load_session_settings"]

BINDING_SCHEMA = "kamerton.prepared-plan-binding/v1"
PLAN_DIRECTORY = Path("build/benchmark/plans")
_HARNESS_PATHS = (
    "canonical-reference/src",
    "canonical-reference",
    "tools/quality/src",
    "tools/test-harness/src",
)
# Machine observation, not configuration: fitness requires this profile to stay unchanged.
_POWER_PROFILE = Path("/sys/class/platform-profile/platform-profile-0/profile")
# Contract: ordered workload prefix length (MAXIMUM_FORWARD_COUNT = 4096) for single-request
# ordinary forwards such as the post-timing memory run and cycle validation; timed sessions cycle
# their K inputs up to SESSION_FORWARD_SAFETY_BOUND (2_147_483_647) rather than stopping here.
_ORDERED_STEPS = 4096


@dataclass(frozen=True, slots=True)
class PreparationOptions:
    gpu_device_path: Path | None = None
    runtime_observation: Path | None = None
    workload_profile: Path | None = None
    # Machine fitness checks changed for this plan (name to number or off); never publishable.
    fitness_overrides: tuple[str, ...] = ()
    # Opt in to standalone CPU build recipes on CPU-only hosts without ROCm; never publishable.
    standalone_cpu_build: bool = False


def _prepare_route_admission(
    root: Path,
    settings: SessionSettings,
    options: PreparationOptions,
    gpu_path: str | None,
) -> tuple[bool, JsonObject | None]:
    route_row = (
        runtime_route(root, settings.execution) if uses_runtime(settings.engine_id) else None
    )
    validate_gpu_path(
        settings.execution,
        gpu_path,
        **({"route": route_row} if route_row is not None else {}),
    )
    standalone_cpu = effective_standalone_cpu_build(
        root,
        settings.engine_id,
        settings.execution,
        requested=options.standalone_cpu_build,
        route=route_row,
    )
    child_environment = _child_environment(root)
    if not standalone_cpu:
        require_rocm_preflight(
            root,
            settings.engine_id,
            settings.execution,
            route=route_row,
            environment=child_environment,
        )
    if uses_runtime(settings.engine_id):
        return standalone_cpu, authenticate_runtime_observation(
            root,
            settings,
            options.runtime_observation,
            child_environment,
            standalone_cpu=standalone_cpu,
        )
    if options.runtime_observation is not None:
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "native routes do not take runtime observations"
        )
    return standalone_cpu, None


def prepare_session_plan(
    root: Path,
    settings_path: Path,
    lock_path: Path,
    history: FileStore,
    *,
    options: PreparationOptions | None = None,
) -> JsonObject:
    """Write and preflight one timed plan and its correctness plan; return their references."""
    options = PreparationOptions() if options is None else options
    root = root.resolve(strict=True)
    settings = load_session_settings(root, settings_path)
    if not lock_path.is_absolute():
        raise BenchmarkError("BENCH_MEASUREMENT_LOCK", "the machine lock needs an absolute path")
    gpu_path = None if options.gpu_device_path is None else str(options.gpu_device_path)
    standalone_cpu, observation = _prepare_route_admission(root, settings, options, gpu_path)
    identity_doc = source_identity(
        root, engine_id=settings.engine_id, standalone_cpu=standalone_cpu
    )
    tree = require_string(identity_doc["source_tree"], "engine source tree")
    profile = observe_sensor(_POWER_PROFILE, numeric=False)
    if profile["status"] != "observed":
        raise BenchmarkError("BENCH_FITNESS", "this machine's power profile cannot be observed")
    identity = _binding_identity(
        root,
        settings,
        _BindingContext(
            tree=tree,
            lock_path=lock_path,
            profile=require_string(profile["value"], "power profile"),
            standalone_cpu=standalone_cpu,
        ),
    )
    if options.workload_profile is not None:
        loader = importlib.import_module(__package__ + ".workload_profile").load_workload_profile
        identity["workload_profile"] = cast(
            "WorkloadProfile", loader(root, options.workload_profile)
        ).reference
    if observation is not None:
        identity["runtime_observation"] = observation
        require_object(identity["machine"], "machine")["environment"] = observation["environment"]
    if gpu_path is not None:
        require_object(identity["machine"], "machine")["gpu_device_path"] = gpu_path
    record_requested_overrides(identity, options.fitness_overrides, observation=observation)
    # One directory per complete binding: plans are evidence, created once and never rewritten.
    digest = sha256_bytes(canonical_json_bytes(identity))
    directory = PLAN_DIRECTORY / f"{settings.plan_id}-{tree[:12]}-{digest[:12]}"
    (root / PLAN_DIRECTORY).mkdir(parents=True, exist_ok=True)
    try:
        (root / directory).mkdir()
    except FileExistsError:
        return _existing(root, directory, settings, identity, history)
    try:
        return _prepare(root, directory, settings, identity, history)
    except BaseException:
        # Only this call's own incomplete files are removed, so a corrected retry can proceed.
        shutil.rmtree(root / directory)
        raise


@dataclass(frozen=True, slots=True)
class _BindingContext:
    tree: str
    lock_path: Path
    profile: str
    standalone_cpu: bool = False


def _binding_identity(
    root: Path,
    settings: SessionSettings,
    context: _BindingContext,
) -> JsonObject:
    """Everything a prepared plan binds besides its own derived files."""
    build: JsonObject
    if settings.engine_id in {"cpp_hip", "cpp_kokkos"}:
        runtime_route(root, settings.execution)
        source = source_identity(root, engine_id=settings.engine_id)
        if source["source_tree"] != context.tree:
            raise BenchmarkError("BENCH_ENGINE_SOURCE", "source changed during plan preparation")
        build = {
            "build_intent": make_cpp_build_intent(
                root,
                settings.engine_id,
                source,
                registered_build_commands(root, settings.engine_id),
            )
        }
    else:
        outputs, runtime = built_outputs(
            root, settings.engine_id, settings.execution, standalone_cpu=context.standalone_cpu
        )
        require_current_build(root, settings.engine_id, context.tree, outputs)
        build = {
            "build_outputs": cast(list[JsonValue], outputs),
            "runtime_inputs": cast(list[JsonValue], runtime),
        }
    return {
        "schema": BINDING_SCHEMA,
        "settings_sha256": settings.sha256,
        "measurement_settings": settings.measurement_settings,
        "decision_digests": settings.document["decision_digests"],
        "engine_source_tree": context.tree,
        **({STANDALONE_CPU_BUILD_FIELD: True} if context.standalone_cpu else {}),
        **build,
        "machine": {
            "lock_identity": str(context.lock_path),
            "power_profile": context.profile,
            "environment": cast(JsonObject, _child_environment(root)),
        },
    }


def _existing(
    root: Path, directory: Path, settings: SessionSettings, identity: JsonObject, history: FileStore
) -> JsonObject:
    """Report an earlier, complete preparation of exactly this binding; refuse anything else."""
    recorded = root / directory / "binding.json"
    try:
        expected = {**identity, "prepared_files": _prepared_files(root, directory)}
        complete = load_json(recorded, "prepared binding") == expected
    except BenchmarkError, OSError:
        complete = False
    if not complete:
        raise BenchmarkError(
            "BENCH_SESSION_SETTINGS",
            f"{directory} exists without this complete binding; a prepared plan is never rewritten",
        )
    return _report(root, directory, settings, history, existing=True)


def _prepared_files(root: Path, directory: Path) -> list[JsonValue]:
    """Bind generated files, not the completion record itself or the surrounding checkout."""
    folder = root / directory
    if folder.is_symlink() or not folder.is_dir():
        raise BenchmarkError("BENCH_SESSION_SETTINGS", "prepared folder is not a directory")
    records: list[JsonValue] = []
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise BenchmarkError("BENCH_SESSION_SETTINGS", "prepared files cannot be symlinks")
        if path.is_dir() or path == folder / "binding.json":
            continue
        # This inventory includes staged native images, not just JSON documents. Hash through
        # the existing singly-linked descriptor boundary without loading a binary into memory.
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                before = os.fstat(descriptor)
                count, digest = descriptor_identity(descriptor, error_code="BENCH_FILE_READ")
                after = os.fstat(descriptor)
                fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns", "st_nlink")
                if count != before.st_size or any(
                    getattr(before, field) != getattr(after, field) for field in fields
                ):
                    raise BenchmarkError("BENCH_FILE_READ", "prepared file changed while hashing")
            finally:
                os.close(descriptor)
        except OSError as error:
            raise BenchmarkError("BENCH_FILE_READ", f"cannot read prepared file {path}") from error
        records.append(
            {"path": path.relative_to(root).as_posix(), "byte_count": count, "sha256": digest}
        )
    return records


def _prepare(
    root: Path, directory: Path, settings: SessionSettings, identity: JsonObject, history: FileStore
) -> JsonObject:
    with closing(FileStore(root / directory)) as store:
        workload, profile_id = _prepared_workload(root, store, directory, settings, identity)
        machine = require_object(identity["machine"], "machine")
        environment = require_object(machine["environment"], "environment")
        observation = identity.get("runtime_observation")
        standalone_cpu = standalone_cpu_flag(identity)
        binding = _route_binding(
            root,
            StorageContext(store, directory),
            settings,
            environment,
            options=_RouteBindingOptions(observation=observation, standalone_cpu=standalone_cpu),
        )
        binding["gpu_device_path"] = machine.get("gpu_device_path")
        compared = "build_intent" if "build_intent" in identity else "build_outputs"
        if binding[compared] != identity[compared]:
            raise BenchmarkError(
                "BENCH_ENGINE_BUILD", "the build changed while its plan was prepared"
            )
        timed = build_plan_document(settings, binding, workload, machine, profile_id=profile_id)
        correctness = derive_correctness_plan_document(timed)
        store.create_once_json(store.root / "plan.json", timed)
        store.create_once_json(store.root / "correctness-plan.json", correctness)
        # Written last: its presence marks a complete preparation of exactly this binding.
        store.create_once_json(
            store.root / "binding.json",
            {**identity, "prepared_files": _prepared_files(root, directory)},
        )
    return _report(root, directory, settings, history, existing=False)


def _prepared_workload(
    root: Path, store: FileStore, directory: Path, settings: SessionSettings, identity: JsonObject
) -> tuple[JsonObject, str | None]:
    """Use the selected network without changing the route or its sampling policy."""
    selected = identity.get("workload_profile")
    if selected is None:
        return _write_workload(root, store, directory, settings), None
    reference = require_object(selected, "workload profile")
    materializer = importlib.import_module(__package__ + ".workload_profile")
    profile = cast(
        "WorkloadProfile",
        materializer.load_workload_profile(
            root, Path(require_string(reference["path"], "profile path"))
        ),
    )
    if profile.reference != reference:
        raise BenchmarkError(
            "BENCH_SESSION_SETTINGS", "workload profile changed during preparation"
        )
    return (
        cast(
            JsonObject,
            materializer.materialize_workload_profile(
                root, store, directory, profile, step_count=_ORDERED_STEPS
            ),
        ),
        profile.diagnostic_id,
    )


def _report(
    root: Path, directory: Path, settings: SessionSettings, history: FileStore, *, existing: bool
) -> JsonObject:
    """Preflight both plans against the run's history, then name the prepared files."""
    for name in ("plan.json", "correctness-plan.json"):
        plan = load_plan(root, directory / name)
        preflight_measurement(root, plan, plan.cells[0], history)
    return {
        "kind": "prepare_session_plan",
        "plan": file_record(root, root / directory / "plan.json"),
        "correctness_plan": file_record(root, root / directory / "correctness-plan.json"),
        "binding": file_record(root, root / directory / "binding.json"),
        "existing": existing,
        "settings": file_record(root, settings.path),
        "policy": "session_time_budget",
        "calibration_session_work_limit": SESSION_FORWARD_SAFETY_BOUND,
    }


def _write_workload(
    root: Path, store: FileStore, directory: Path, settings: SessionSettings
) -> JsonObject:
    """Bind the case's own seed, model and one logical input/target batch at every forward."""
    answers = answers_root(root)
    artifacts = case_artifacts(root, settings)
    configuration = parse_json_bytes(
        authenticated_reference(answers, artifacts["configuration"]), "case configuration"
    )
    initialization = parse_json_bytes(
        authenticated_reference(answers, artifacts["initialization_record"]), "initialization"
    )
    seed: JsonObject = {"parameter_seed": require_string(initialization["parameter_seed"], "seed")}
    store.create_once_bytes(store.root / "seed.json", canonical_json_bytes(seed))
    case = settings.case
    store.create_once_json(
        store.root / "descriptor.json",
        {
            "schema": DIAGNOSTIC_WORKLOAD_SCHEMA,
            "diagnostic_id": f"{settings.plan_id}-{case['roster_id']}-{case['numeric_mode']}",
            "source_case": artifacts["case"],
            "ordered_step_count": _ORDERED_STEPS,
            "qualification": None,
            "canonical_case": False,
            "accepted_baseline": False,
            "cross_engine_comparison": False,
            "scope": "single_route_only",
            "input_policy": "The case's one logical input and target batch at every forward.",
            "trajectory": "Fixed seeded weights, forward only; the target labels the final loss.",
        },
    )
    retained = {
        name: retained_answer(root, store, directory, name, artifacts[role])
        for name, role in (
            ("input.tpk", "logical_input"),
            ("target.tpk", "logical_target"),
            ("freeze.json", "apply01_freeze_selection"),
        )
    }
    pair: JsonObject = {"input": retained["input.tpk"], "target": retained["target.tpk"]}
    store.create_once_json(
        store.root / "workload.json",
        {
            "schema": "kamerton.benchmark-workload/v1",
            "model_configuration": configuration["model_configuration"],
            "workload_configuration": configuration["workload_configuration"],
            "optimizer_configuration": None,
            "initialization_input": file_record(root, root / directory / "seed.json"),
            "freeze_selection": retained["freeze.json"],
            "scenario_manifest": file_record(root, root / directory / "descriptor.json"),
            "steps": [deepcopy(pair) for _ in range(_ORDERED_STEPS)],
        },
    )
    return file_record(root, root / directory / "workload.json")


@dataclass(frozen=True, slots=True)
class _RouteBindingOptions:
    observation: JsonValue = None
    standalone_cpu: bool = False


def _route_binding(
    root: Path,
    storage: StorageContext,
    settings: SessionSettings,
    child: JsonObject,
    *,
    options: _RouteBindingOptions | None = None,
) -> JsonObject:
    """Bind this checkout's built executable, its runtime inputs and the build's environment."""
    resolved_options = _RouteBindingOptions() if options is None else options
    observation, standalone_cpu = resolved_options.observation, resolved_options.standalone_cpu
    if settings.engine_id in {"cpp_hip", "cpp_kokkos"}:
        runtime_route(root, settings.execution)
        intent = make_cpp_build_intent(
            root,
            settings.engine_id,
            source_identity(root, engine_id=settings.engine_id),
            registered_build_commands(root, settings.engine_id),
        )
        return {
            "build_intent": intent,
            "argv": [str(root / str(intent["output_path"]))],
            "environment": deepcopy(child),
            "runtime_inputs": [],
            "qualification": None,
            "gpu_device_path": None,
        }
    observed = None if observation is None else require_object(observation, "runtime observation")
    if uses_runtime(settings.engine_id):
        if observed is None:
            raise BenchmarkError(
                "BENCH_RUNTIME_IDENTITY", "authenticated runtime observation is absent"
            )
        argv = [
            require_string(value, "runtime argument")
            for value in require_array(observed["argv"], "runtime argv")
        ]
        outputs = [
            require_object(value, "runtime output")
            for value in require_array(observed["build_outputs"], "runtime outputs")
        ]
        runtime = [
            require_object(value, "runtime input")
            for value in require_array(observed["inputs"], "runtime inputs")
        ]
    elif settings.engine_id == "mojo":
        argv, outputs, runtime = mojo_outputs(root, standalone_cpu=standalone_cpu)
    elif settings.engine_id.startswith("rust_"):
        argv, outputs, runtime = rust_outputs(
            root, storage, settings.engine_id, child, standalone_cpu=standalone_cpu
        )
    else:
        argv, outputs, runtime = dotnet_outputs(root, settings.engine_id, settings.execution)
    closure = runtime_input_closure(
        root,
        settings.engine_id,
        cast(list[JsonValue], runtime),
        execution=settings.execution,
        standalone_cpu=standalone_cpu,
    )
    return {
        "argv": cast(list[JsonValue], argv),
        "environment": deepcopy(child),
        "runtime_inputs": closure,
        "build_outputs": cast(list[JsonValue], outputs),
        "producer_identity_sha256": (
            observed["producer_identity_sha256"] if observed is not None else outputs[0]["sha256"]
        ),
        "qualification": None,
        "gpu_device_path": None,
        **({STANDALONE_CPU_BUILD_FIELD: True} if standalone_cpu else {}),
    }


def _child_environment(root: Path) -> dict[str, str]:
    """The closed environment the engine runs with: the build's own, plus the harness paths.

    Every recorded environment (binding, route and runtime observation) starts here. The
    machine-local tuning store and phase are left out: the launch passes them from its own
    environment and refuses a route that records either.
    """
    process = importlib.import_module("kamerton_build.process_environment")
    child = without_machine_local_settings(
        cast(dict[str, str], process.environment(process.caller_environment(), root=root))
    )
    child["PYTHONPATH"] = ":".join(str(root / path) for path in _HARNESS_PATHS)
    child["KAMERTON_CANONICAL_PYTHON"] = str(root / ".venv/bin/python")
    return child
