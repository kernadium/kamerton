"""Active public route and profile roster resolution for privacy-safe result rows."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ...jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    read_regular_file,
    require_array,
    require_exact_fields,
    require_object,
    require_string,
    sha256_bytes,
)
from ...preview.comparison_anchors import comparison_anchor_routes, verify_anchor_report_identity
from ...preview.preview_routes import (
    FORWARD_SESSION_SUFFIX,
    format_route_table_name,
    plan_route_id,
    registered_routes,
)
from ...training_timing.training_profiles import release_training_profiles

if TYPE_CHECKING:
    from ...forward_session.workload_profile import WorkloadProfile

_SETTINGS_PATH = "benchmarks/forward-session-settings.json"
_PLAN_SUFFIX = f"{FORWARD_SESSION_SUFFIX}.json"


@dataclass(frozen=True, slots=True)
class PublicResultRoute:
    engine_id: str
    backend_id: str
    provider_id: str
    target: str
    number_type: str
    plan_id: str
    name: str
    ranked: bool
    configuration_id: str
    target_id: str
    device_id: str
    execution_mode: str | None = None

    @property
    def route_id(self) -> str:
        """Selector used by the ordinary route and training commands."""
        return plan_route_id(self.plan_id)

    @property
    def table_name(self) -> str:
        """Route label for results-table rows, adding the execution-mode mark where declared."""
        return format_route_table_name(self.name, self.execution_mode)

    def matches_execution(self, requested: JsonObject) -> bool:
        expected = {
            "engine_id": self.engine_id,
            "backend_id": self.backend_id,
            "compute_dtype": self.number_type,
            "configuration_id": self.configuration_id,
            "target_id": self.target_id,
            "provider_id": self.provider_id,
            "device_id": self.device_id,
        }
        return all(requested.get(key) == value for key, value in expected.items())


def public_result_routes(root: Path) -> tuple[PublicResultRoute, ...]:
    """Resolve ranked and unranked public routes in canonical roster order."""
    ranked = registered_routes(root)
    active_plans = _active_plan_paths(root)
    expected_plans = {f"benchmarks/plans/{route.plan_id}.json" for route in ranked}
    if expected_plans != active_plans:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "registered plans differ from benchmark definition"
        )
    resolved: list[PublicResultRoute] = []
    for route in ranked:
        relative = f"benchmarks/plans/{route.plan_id}.json"
        settings = load_json(root / relative, "registered forward route")
        execution = require_object(settings["requested_execution"], "requested execution")
        if require_string(settings["plan_id"], "plan id") != route.plan_id:
            raise BenchmarkError("BENCH_PUBLIC_RESULT", "registered plan path and id differ")
        resolved.append(
            PublicResultRoute(
                engine_id=route.engine_id,
                backend_id=require_string(execution["backend_id"], "backend id"),
                provider_id=require_string(execution["provider_id"], "provider id"),
                target=route.device,
                number_type=route.compute_dtype,
                plan_id=route.plan_id,
                name=route.name,
                ranked=True,
                configuration_id=require_string(execution["configuration_id"], "configuration id"),
                target_id=require_string(execution["target_id"], "target id"),
                device_id=require_string(execution["device_id"], "device id"),
                execution_mode=route.execution_mode,
            )
        )
    for anchor in comparison_anchor_routes(root, ranked_routes=ranked):
        relative_path = f"benchmarks/plans/comparison-anchors/{anchor.plan_id}.json"
        anchor_file = root / relative_path
        if not anchor_file.is_file():
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT",
                f"missing comparison anchor plan file: {relative_path}",
            )
        settings = load_json(anchor_file, "registered unranked comparison route")
        if settings.get("plan_id") != anchor.plan_id:
            raise BenchmarkError("BENCH_PUBLIC_RESULT", "unranked route plan identity differs")
        verify_anchor_report_identity(anchor, settings)
        execution = require_object(settings["requested_execution"], "requested execution")
        resolved.append(
            PublicResultRoute(
                engine_id=anchor.engine_id,
                backend_id=anchor.backend_id,
                provider_id=anchor.provider_id,
                target=anchor.device,
                number_type=anchor.compute_dtype,
                plan_id=anchor.plan_id,
                name=anchor.name,
                ranked=False,
                configuration_id=anchor.configuration_id,
                target_id=anchor.target_id,
                device_id=require_string(execution["device_id"], "device id"),
                execution_mode=anchor.execution_mode,
            )
        )
    return tuple(resolved)


def _active_plan_paths(root: Path) -> set[str]:
    document = load_json(root / "benchmarks/benchmark-definition.json", "benchmark definition")
    if document.get("schema") != "kamerton.benchmark-definition/v1":
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "benchmark definition version differs")
    seen: set[str] = set()
    plan_paths: set[str] = set()
    for item in require_array(document.get("timing_plans"), "timing plans"):
        record = require_object(item, "timing plan record")
        require_exact_fields(record, frozenset({"path", "sha256"}), "timing plan record")
        relative = require_string(record["path"], "timing plan path")
        pure = Path(relative)
        if pure.is_absolute() or ".." in pure.parts:
            raise BenchmarkError("BENCH_PUBLIC_RESULT", "timing plan path escapes repository")
        is_plan = pure.parent == Path("benchmarks/plans") and relative.endswith(_PLAN_SUFFIX)
        if not is_plan and relative != _SETTINGS_PATH:
            raise BenchmarkError("BENCH_PUBLIC_RESULT", "timing plan path is outside roster")
        if relative in seen:
            raise BenchmarkError("BENCH_PUBLIC_RESULT", "duplicate registered timing plan")
        plan_path = root / relative
        if (
            not plan_path.is_file()
            or sha256_bytes(read_regular_file(plan_path)) != record["sha256"]
        ):
            raise BenchmarkError("BENCH_PUBLIC_RESULT", "registered timing plan digest differs")
        seen.add(relative)
        if is_plan:
            plan_paths.add(relative)
    return plan_paths


def validate_registered_route(root: Path, route: JsonObject) -> PublicResultRoute:
    expected = resolve_public_route(root, require_string(route["plan_id"], "public plan id"))
    if route != public_route_document(expected):
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "public route differs from active roster")
    return expected


def resolve_public_route(
    root: Path, selector: str, *, accept_route_id: bool = False
) -> PublicResultRoute:
    matches = [
        route
        for route in public_result_routes(root)
        if selector == route.plan_id or (accept_route_id and selector == route.route_id)
    ]
    if len(matches) != 1:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "requested route is not in the active roster")
    return matches[0]


def public_route_document(route: PublicResultRoute) -> JsonObject:
    return {
        "engine_id": route.engine_id,
        "backend_id": route.backend_id,
        "provider_id": route.provider_id,
        "target": route.target,
        "number_type": route.number_type,
        "plan_id": route.plan_id,
        "name": route.name,
        "ranked": route.ranked,
    }


def registered_profile_paths(root: Path) -> dict[str, tuple[str, Path]]:
    """Authenticate committed network and training profiles, mapping id to (operation, path)."""
    # Loaded on use, matching preview_routes and training_profiles, so CLI startup does not
    # import canonical-reference until profile authentication runs.
    loader = importlib.import_module("...forward_session.workload_profile", __package__)
    network_paths = sorted((root / "benchmarks/profiles").glob("network-*.json"))
    if not network_paths:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "no network profile is committed")
    profiles: dict[str, tuple[str, Path]] = {}
    for path in network_paths:
        profile = cast(
            "WorkloadProfile",
            loader.load_workload_profile(root, path.relative_to(root)),
        )
        if profile.diagnostic_id in profiles:
            raise BenchmarkError("BENCH_PUBLIC_RESULT", "duplicate registered profile id")
        profiles[profile.diagnostic_id] = ("forward", path)
    for training in release_training_profiles(root):
        if training.point_id in profiles:
            raise BenchmarkError("BENCH_PUBLIC_RESULT", "duplicate registered profile id")
        training_path = root / require_string(training.reference["path"], "training profile path")
        profiles[training.point_id] = ("ordinary_train_session_completed_work_v1", training_path)
    return profiles


def registered_profiles(root: Path) -> dict[str, str]:
    """Authenticate committed network and training profiles, mapping profile_id to operation."""
    return {
        profile_id: operation
        for profile_id, (operation, _path) in registered_profile_paths(root).items()
    }
