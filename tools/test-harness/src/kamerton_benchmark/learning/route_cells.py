"""Build correctness learning-task plan cells across the 19 registered routes."""

from __future__ import annotations

import shutil
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass
from glob import escape
from pathlib import Path
from typing import cast

from ..forward_session.plan_preparation import _child_environment
from ..forward_session.route_outputs import (
    dotnet_outputs,
    mojo_outputs,
    rust_outputs,
)
from ..forward_session.runtime_observation import (
    ObservationOptions,
    authenticate_runtime_observation,
    observe_session_runtime,
)
from ..forward_session.runtime_routes import runtime_environment, runtime_route, uses_runtime
from ..forward_session.settings import load_session_settings
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
)
from ..measurement.measurement_build import registered_build_commands
from ..measurement.measurement_routes import runtime_input_closure
from ..models import BenchmarkPlan, load_plan
from ..runtime.route_inputs import make_cpp_build_intent, validate_route_references
from ..runtime.runtime_identity import source_identity
from ..runtime.standalone_cpu_build import require_rocm_preflight_without_standalone
from ..storage.artifacts import file_record
from ..storage.store import FileStore
from .datasets import DEFAULT_DATASET
from .route_discovery import (
    TRAIN_OPERATION,
    TRAIN_PHASE,
    LearningRouteDescriptor,
    decision_digests,
    discover_registered_routes,
    learning_measurement_parameters,
    resolve_gpu_device_path,
    select_learning_routes,
    single_route_cell,
)
from .settings import resolve_output_directory, write_clean_bytes
from .task_generation import PreparedLearningTask


@dataclass(frozen=True, slots=True)
class RouteAdmissionStatus:
    """Admission status for one registered learning route."""

    route_id: str
    engine_id: str
    backend_id: str
    device: str
    status: str
    cell_id: str | None
    reason: str | None


@dataclass(frozen=True, slots=True)
class PlanPreparationOptions:
    """Explicit caller options for preparing route cells without ambient defaults."""

    route_selector: str | None = None
    lock_path: Path = Path("/invalid")
    gpu_device_path: Path | None = None
    runtime_observation: Path | None = None
    observe_runtime: bool = False
    power_profile: str | None = None
    sysfs_drm_root: Path = Path("/sys/class/drm")


@dataclass(frozen=True, slots=True)
class PreparedLearningPlan:
    """Generated plan (when admitted cells exist) and complete per-route statuses."""

    output_directory: Path
    plan_path: Path | None
    route_status_path: Path
    plan: BenchmarkPlan | None
    statuses: tuple[RouteAdmissionStatus, ...]


def _candidate_observation_paths(
    root: Path,
    output_directory: Path,
    route_id: str,
    plan_id: str,
    explicit_observation: Path | None,
) -> list[Path]:
    if explicit_observation is not None:
        return [explicit_observation]
    candidates: list[Path] = []
    local = output_directory / "runtime-observations" / route_id / "runtime-identity.json"
    if local.is_file():
        candidates.append(local.relative_to(root))
    shared = root / "build/benchmark/runtime-observations"
    if shared.is_dir():
        pattern = f"{escape(plan_id)}-*/runtime-identity.json"
        candidates.extend(
            match.relative_to(root) for match in sorted(shared.glob(pattern), reverse=True)
        )
    return candidates


def _runtime_binding(
    root: Path,
    output_directory: Path,
    route: LearningRouteDescriptor,
    options: PlanPreparationOptions,
    gpu_device_path: str | None,
) -> JsonObject:
    settings = load_session_settings(root, route.template_path)
    base_environment = _child_environment(root)
    observation: JsonObject | None = None
    for candidate in _candidate_observation_paths(
        root, output_directory, route.route_id, settings.plan_id, options.runtime_observation
    ):
        try:
            observation = authenticate_runtime_observation(
                root, settings, candidate, base_environment
            )
            break
        except BenchmarkError:
            if options.runtime_observation is not None:
                raise
    if observation is None and options.observe_runtime:
        route_row = runtime_route(root, settings.execution)
        require_rocm_preflight_without_standalone(
            root,
            settings.engine_id,
            settings.execution,
            route=route_row,
            environment=base_environment,
        )
        gpu_argument = None if gpu_device_path is None else Path(gpu_device_path)
        observed = observe_session_runtime(
            root,
            route.template_path,
            options.lock_path,
            options=ObservationOptions(gpu_device_path=gpu_argument),
        )
        reference = require_object(observed["runtime_observation"], "runtime observation")
        observation = authenticate_runtime_observation(
            root,
            settings,
            Path(require_string(reference["path"], "runtime observation path")),
            base_environment,
        )
    if observation is None:
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY",
            "runtime observation is absent; pass --runtime-observation or --observe-runtime",
        )
    child_environment = runtime_environment(
        root,
        route.requested_execution,
        cast(dict[str, str], require_object(observation["environment"], "observed environment")),
    )
    closure = runtime_input_closure(
        root,
        route.engine_id,
        list(require_array(observation["inputs"], "runtime inputs")),
        execution=route.requested_execution,
    )
    return {
        "argv": list(require_array(observation["argv"], "runtime argv")),
        "environment": cast(JsonObject, child_environment),
        "runtime_inputs": closure,
        "build_outputs": list(require_array(observation["build_outputs"], "runtime outputs")),
        "producer_identity_sha256": require_string(
            observation["producer_identity_sha256"], "producer_identity_sha256"
        ),
        "qualification": None,
        "gpu_device_path": gpu_device_path,
    }


_RUST_STAGING_ROOT = Path("build/benchmark/training-staging")


def _prepare_staging_directory(root: Path, output_directory: Path, route_id: str) -> Path:
    resolved_root = root.resolve(strict=True)
    resolved_output = resolve_output_directory(resolved_root, output_directory)
    relative_output = resolved_output.relative_to(resolved_root).as_posix()
    scope_digest = sha256_bytes(
        canonical_json_bytes({"output_directory": relative_output, "route_id": route_id})
    )[:16]
    staging = resolve_output_directory(
        resolved_root, _RUST_STAGING_ROOT / f"{route_id}-{scope_digest}"
    )
    if staging.parent.is_symlink() or staging.is_symlink():
        raise BenchmarkError("BENCH_LEARNING_OUTPUT", "staging directory traverses a symlink")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    return staging


def _cpp_build_intent_binding(
    root: Path,
    route: LearningRouteDescriptor,
    child_environment: JsonObject,
    gpu_device_path: str | None,
) -> JsonObject:
    runtime_route(root, route.requested_execution)
    intent = make_cpp_build_intent(
        root,
        route.engine_id,
        source_identity(root, engine_id=route.engine_id),
        registered_build_commands(root, route.engine_id),
    )
    return {
        "build_intent": intent,
        "argv": [str(root / str(intent["output_path"]))],
        "environment": deepcopy(child_environment),
        "runtime_inputs": [],
        "qualification": None,
        "gpu_device_path": gpu_device_path,
    }


def _compiled_route_binding(
    root: Path,
    output_directory: Path,
    route: LearningRouteDescriptor,
    gpu_device_path: str | None,
) -> JsonObject:
    child_environment = _child_environment(root)
    if route.engine_id in {"cpp_hip", "cpp_kokkos"}:
        return _cpp_build_intent_binding(
            root, route, cast(JsonObject, child_environment), gpu_device_path
        )
    if route.engine_id == "mojo":
        argv, outputs, runtime = mojo_outputs(root)
    elif route.engine_id.startswith("rust_"):
        staging = _prepare_staging_directory(root, output_directory, route.route_id)
        with closing(FileStore(staging)) as staging_store:
            argv, outputs, runtime = rust_outputs(
                root,
                (staging_store, staging.relative_to(root)),
                route.engine_id,
                cast(JsonObject, child_environment),
            )
    else:
        argv, outputs, runtime = dotnet_outputs(root, route.engine_id, route.requested_execution)
    closure = runtime_input_closure(
        root,
        route.engine_id,
        cast(list[JsonValue], runtime),
        execution=route.requested_execution,
    )
    return {
        "argv": cast(list[JsonValue], argv),
        "environment": deepcopy(cast(JsonObject, child_environment)),
        "runtime_inputs": closure,
        "build_outputs": cast(list[JsonValue], outputs),
        "producer_identity_sha256": require_string(
            outputs[0]["sha256"], "producer_identity_sha256"
        ),
        "qualification": None,
        "gpu_device_path": gpu_device_path,
    }


def build_route_binding(
    root: Path,
    output_directory: Path,
    route: LearningRouteDescriptor,
    options: PlanPreparationOptions,
) -> JsonObject:
    """Bind one route's executable, runtime inputs and device for an ordinary train cell.

    A route the harness cannot bind for training raises the refusal that says why.
    """
    route_row = (
        runtime_route(root, route.requested_execution) if uses_runtime(route.engine_id) else None
    )
    gpu_device_path = resolve_gpu_device_path(
        route.requested_execution,
        route=route_row,
        explicit_gpu_path=options.gpu_device_path,
        sysfs_drm_root=options.sysfs_drm_root,
    )
    binding = (
        _runtime_binding(root, output_directory, route, options, gpu_device_path)
        if uses_runtime(route.engine_id)
        else _compiled_route_binding(root, output_directory, route, gpu_device_path)
    )
    validate_route_references(
        binding,
        engine=route.engine_id,
        operation=TRAIN_OPERATION,
        phase=TRAIN_PHASE,
    )
    return binding


def _write_route_statuses(
    output_directory: Path,
    dataset: str,
    optimizer_variant: str,
    statuses: list[RouteAdmissionStatus],
) -> Path:
    status_path = output_directory / "route-status.json"
    admitted = sum(1 for item in statuses if item.status == "admitted")
    rows: list[JsonValue] = [
        {
            "route_id": item.route_id,
            "engine_id": item.engine_id,
            "backend_id": item.backend_id,
            "device": item.device,
            "status": item.status,
            "cell_id": item.cell_id,
            "reason": item.reason,
        }
        for item in statuses
    ]
    write_clean_bytes(
        status_path,
        canonical_json_bytes(
            {
                "schema": "kamerton.learning-route-status/v1",
                "dataset": dataset,
                "optimizer_variant": optimizer_variant,
                "admitted_count": admitted,
                "not_admitted_count": len(statuses) - admitted,
                "routes": rows,
            }
        ),
    )
    return status_path


def prepare_learning_plan(
    repository_root: Path,
    prepared_task: PreparedLearningTask,
    *,
    options: PlanPreparationOptions,
) -> PreparedLearningPlan:
    """Prepare correctness train plan cells for one or all registered routes."""
    variant = prepared_task.optimizer_variant
    root = repository_root.resolve(strict=True)
    output_directory = resolve_output_directory(root, prepared_task.output_directory)
    selected = select_learning_routes(discover_registered_routes(root), options.route_selector)
    digests = decision_digests(root)
    parameters = learning_measurement_parameters(
        root, digests, options.lock_path, options.power_profile
    )
    profile_reference = file_record(root, prepared_task.workload_path)
    cells: list[JsonObject] = []
    statuses: list[RouteAdmissionStatus] = []
    dataset_slug = prepared_task.dataset.replace("_", "-")
    for route in selected:
        try:
            binding = build_route_binding(root, output_directory, route, options)
            identities = (
                f"learning-{route.route_id}-{variant}".replace("_", "-"),
                f"{dataset_slug}-{variant}".replace("_", "-"),
            )
            cell = single_route_cell(route, identities, profile_reference, binding)
            cells.append(cell)
            statuses.append(
                RouteAdmissionStatus(
                    route.route_id,
                    route.engine_id,
                    route.backend_id,
                    route.device,
                    "admitted",
                    str(cell["cell_id"]),
                    None,
                )
            )
        except BenchmarkError as error:
            statuses.append(
                RouteAdmissionStatus(
                    route.route_id,
                    route.engine_id,
                    route.backend_id,
                    route.device,
                    "not_admitted",
                    None,
                    f"{error.code}: {error}",
                )
            )
    status_path = _write_route_statuses(
        output_directory, prepared_task.dataset, prepared_task.optimizer_variant, statuses
    )
    if not cells:
        return PreparedLearningPlan(output_directory, None, status_path, None, tuple(statuses))
    plan_id = (
        f"learning-task-{prepared_task.optimizer_variant}".replace("_", "-")
        if prepared_task.dataset == DEFAULT_DATASET
        else f"learning-task-{dataset_slug}-{prepared_task.optimizer_variant}".replace("_", "-")
    )
    plan_path = output_directory / "plan.json"
    write_clean_bytes(
        plan_path,
        canonical_json_bytes(
            {
                "schema": "kamerton.benchmark-plan/v1",
                "plan_id": plan_id,
                "run_mode": "development",
                "report_kind": "correctness",
                "publication_eligible": False,
                "decision_digests": digests,
                "cells": cast(list[JsonValue], cells),
                "measurement_parameters": parameters,
            }
        ),
    )
    return PreparedLearningPlan(
        output_directory, plan_path, status_path, load_plan(root, plan_path), tuple(statuses)
    )
