"""Discover registered learning routes, sysfs GPU targets and measurement settings."""

from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from ..forward_session.plan_preparation import _POWER_PROFILE
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    read_regular_file,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
)
from ..machine.measurement_fitness import named_route_key, physical_target
from ..machine.power_policy import observe_sensor
from ..measurement.measurement_parameters import (
    authenticated_meas,
    train_session_parameters,
)
from ..measurement.measurement_routes import validate_gpu_path
from ..preview.preview_routes import load_route_name_records, plan_route_id
from ..train_session.parameters import TRAIN_SESSION_BASIS
from .result import LEARNING_STEP_COUNT

_PLAN_TEMPLATES_DIRECTORY = Path("benchmarks/plans")
_CARD_PATTERN = re.compile(r"card[0-9]+\Z", flags=re.ASCII)
TRAIN_OPERATION = "train"
TRAIN_PHASE = TRAIN_SESSION_BASIS


@dataclass(frozen=True, slots=True)
class LearningRouteDescriptor:
    """A route's execution settings and resource limits for preparing ordinary workloads."""

    route_id: str
    engine_id: str
    backend_id: str
    display_name: str
    device: str
    template_path: Path
    requested_execution: JsonObject
    estimated_memory_bytes: int
    timeout_seconds: int
    iteration_batch_size: int

    @classmethod
    def from_template(
        cls, path: Path, document: JsonObject, *, display_name: str, device: str
    ) -> LearningRouteDescriptor:
        plan_id = require_string(document["plan_id"], "template plan_id")
        execution = require_object(document["requested_execution"], "requested_execution")
        limits = require_object(document["cell"], "template cell defaults")
        return cls(
            route_id=plan_route_id(plan_id),
            engine_id=require_string(execution["engine_id"], "template engine_id"),
            backend_id=require_string(execution["backend_id"], "template backend_id"),
            display_name=display_name,
            device=device,
            template_path=path,
            requested_execution=execution,
            estimated_memory_bytes=require_integer(
                limits["estimated_memory_bytes"], 1, 1 << 50, "estimated_memory_bytes"
            ),
            timeout_seconds=require_integer(limits["timeout_seconds"], 1, 3600, "timeout_seconds"),
            iteration_batch_size=require_integer(
                limits["iteration_batch_size"], 1, 1, "iteration_batch_size"
            ),
        )


def _load_plan_templates(root: Path) -> dict[tuple[str, str, str], tuple[Path, JsonObject]]:
    directory = root / _PLAN_TEMPLATES_DIRECTORY
    templates: dict[tuple[str, str, str], tuple[Path, JsonObject]] = {}
    for path in sorted(directory.glob("*-forward-session.json")):
        document = load_json(path, "forward session route template")
        execution = require_object(document["requested_execution"], "requested_execution")
        key = named_route_key(execution)
        if key in templates:
            raise BenchmarkError("BENCH_LEARNING_ROUTE", f"duplicate template for route {key}")
        templates[key] = (path.relative_to(root), document)
    return templates


def discover_registered_routes(repository_root: Path) -> tuple[LearningRouteDescriptor, ...]:
    """Return all 19 registered routes ordered by benchmarks/route-names.json."""
    root = repository_root.resolve(strict=True)
    records, _families = load_route_name_records(root)
    templates = _load_plan_templates(root)
    descriptors: list[LearningRouteDescriptor] = []
    for record in records:
        device = record["device"]
        key = (record["engine_id"], record["backend_id"], device)
        if key not in templates:
            raise BenchmarkError(
                "BENCH_LEARNING_ROUTE", f"missing session template for route {key}"
            )
        template_path, template_document = templates.pop(key)
        descriptors.append(
            LearningRouteDescriptor.from_template(
                template_path,
                template_document,
                display_name=record["name"],
                device=device,
            )
        )
    if templates:
        raise BenchmarkError(
            "BENCH_LEARNING_ROUTE", f"unregistered session templates: {templates.keys()}"
        )
    return tuple(descriptors)


def matching_routes(
    routes: tuple[LearningRouteDescriptor, ...], route_selector: str
) -> list[LearningRouteDescriptor]:
    """Prefer explicit route names to an engine name that could designate several devices."""
    normalized = route_selector.strip().lower().replace("_", "-")
    exact = [
        route
        for route in routes
        if route_selector
        in {
            route.route_id,
            f"{route.engine_id}:{route.backend_id}",
            f"{route.route_id}-forward-session",
        }
        or route.route_id == normalized
    ]
    return exact or [route for route in routes if route.engine_id == route_selector]


def select_learning_routes(
    routes: tuple[LearningRouteDescriptor, ...], route_selector: str | None
) -> tuple[LearningRouteDescriptor, ...]:
    """Select one or all registered routes cleanly with explicit ambiguity errors."""
    if route_selector is None:
        return routes
    matches = matching_routes(routes, route_selector)
    if len(matches) == 1:
        return (matches[0],)
    if len(matches) > 1:
        choices = ", ".join(route.route_id for route in matches)
        raise BenchmarkError(
            "BENCH_LEARNING_ROUTE", f"ambiguous route '{route_selector}'; choose from: {choices}"
        )
    available = ", ".join(route.route_id for route in routes)
    raise BenchmarkError(
        "BENCH_LEARNING_ROUTE", f"unknown route '{route_selector}'; available routes: {available}"
    )


def resolve_gpu_device_path(
    execution: JsonObject,
    *,
    route: JsonObject | None,
    explicit_gpu_path: Path | None,
    sysfs_drm_root: Path,
) -> str | None:
    """Resolve and validate the sysfs GPU path for GPU routes, or enforce None for CPU routes."""
    target = physical_target(execution, route)
    if target != "gpu":
        validate_gpu_path(
            execution,
            None if explicit_gpu_path is None else str(explicit_gpu_path),
            route=route,
        )
        return None
    if explicit_gpu_path is not None:
        validate_gpu_path(execution, str(explicit_gpu_path), route=route)
        return str(explicit_gpu_path)
    cards = (
        sorted(
            path / "device"
            for path in sysfs_drm_root.iterdir()
            if _CARD_PATTERN.fullmatch(path.name) is not None and (path / "device").exists()
        )
        if sysfs_drm_root.is_dir()
        else []
    )
    if len(cards) != 1:
        raise BenchmarkError(
            "BENCH_FITNESS_DEVICE",
            "GPU sysfs device path unavailable or ambiguous; pass --gpu-device-path",
        )
    selected = str(cards[0])
    validate_gpu_path(execution, selected, route=route)
    return selected


def decision_digests(root: Path) -> JsonObject:
    """Return pinned SHA-256 digests for MEAS-001 and SCEN-001."""
    return {
        name: sha256_bytes(read_regular_file(root / "spec/decisions" / f"{name}.json"))
        for name in ("MEAS-001", "SCEN-001")
    }


def learning_measurement_parameters(
    root: Path, digests: JsonObject, lock_path: Path, explicit_power_profile: str | None
) -> JsonObject:
    """Construct validated train-session parameters for a learning correctness plan."""
    parameters = selected_train_parameters(
        root,
        digests,
        lock_path,
        explicit_power_profile,
        train_cycle_length=LEARNING_STEP_COUNT,
    )
    parameters.pop("state_retention", None)
    return parameters


def resolve_power_profile(explicit_power_profile: str | None) -> str:
    """Return the explicitly supplied power profile or observe the host power profile."""
    if explicit_power_profile is not None:
        return explicit_power_profile
    observed = observe_sensor(_POWER_PROFILE, numeric=False)
    if observed["status"] != "observed":
        raise BenchmarkError("BENCH_FITNESS", "this machine's power profile cannot be observed")
    return require_string(observed["value"], "power profile")


def selected_train_parameters_from_policy(
    policy: JsonObject,
    lock_path: Path,
    explicit_power_profile: str | None,
    *,
    train_cycle_length: int,
) -> JsonObject:
    """Build MEAS-001 train-session parameters from an already-authenticated policy object."""
    if not lock_path.is_absolute() or ".." in lock_path.parts:
        raise BenchmarkError("BENCH_MEASUREMENT_LOCK", "machine lock must be a clean absolute path")
    parameters = train_session_parameters(
        policy, train_cycle_length=train_cycle_length, change=None
    )
    fitness = require_object(parameters["fitness"], "fitness")
    fitness["power_profile"] = resolve_power_profile(explicit_power_profile)
    parameters["lock_identity"] = str(lock_path)
    return parameters


def selected_train_parameters(
    root: Path,
    digests: JsonObject,
    lock_path: Path,
    explicit_power_profile: str | None,
    *,
    train_cycle_length: int,
) -> JsonObject:
    """The selected MEAS-001 train-session parameters, this machine's power profile and lock."""
    return selected_train_parameters_from_policy(
        authenticated_meas(root, digests),
        lock_path,
        explicit_power_profile,
        train_cycle_length=train_cycle_length,
    )


def single_route_cell(
    route: LearningRouteDescriptor,
    identities: tuple[str, str],
    profile_reference: JsonObject,
    binding: JsonObject,
) -> JsonObject:
    """Build one train cell dictionary, named (cell id, profile id), for an admitted route."""
    cell_id, profile_id = identities
    return {
        "cell_id": cell_id,
        "engine_id": route.engine_id,
        "backend_id": route.backend_id,
        "profile_id": profile_id,
        "phase_id": TRAIN_PHASE,
        "operation": TRAIN_OPERATION,
        "requested_execution": deepcopy(route.requested_execution),
        "estimated_memory_bytes": route.estimated_memory_bytes,
        "timeout_seconds": route.timeout_seconds,
        "iteration_batch_size": route.iteration_batch_size,
        "training_profile": profile_reference,
        "route_binding": binding,
    }
