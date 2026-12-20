"""Validate portable forward-session settings before binding a machine or writing plans."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    parse_json_bytes,
    read_regular_file,
    require_exact_fields,
    require_object,
    require_string,
    sha256_bytes,
)
from ..measurement.fitness_plan_overrides import attach_fitness_overrides
from ..measurement.measurement_parameters import authenticated_meas, forward_session_parameters
from ..preview.comparison_anchors import comparison_anchor_routes, verify_anchor_report_identity
from ..preview.preview_routes import registered_routes
from . import plan_identity
from .parameters import SESSION_BASIS, session_route_matches
from .time_budget import validate_time_budget

SETTINGS_SCHEMA = "kamerton.forward-session-settings/v1"
MEASUREMENT_SETTINGS_PATH = Path("benchmarks/forward-session-settings.json")
_SETTINGS_FIELDS = frozenset(
    {
        "schema",
        "plan_id",
        "requested_execution",
        "workload_case",
        "cell",
        "measurement_settings",
    }
)
_CELL_FIELDS = frozenset({"estimated_memory_bytes", "iteration_batch_size", "timeout_seconds"})


@dataclass(frozen=True, slots=True)
class SessionSettings:
    """One committed settings file, validated before anything is written."""

    path: Path
    sha256: str
    document: JsonObject
    measurement_settings: JsonObject

    @property
    def plan_id(self) -> str:
        return require_string(self.document["plan_id"], "plan id")

    @property
    def execution(self) -> JsonObject:
        return require_object(self.document["requested_execution"], "requested execution")

    @property
    def engine_id(self) -> str:
        return require_string(self.execution["engine_id"], "engine id")

    @property
    def case(self) -> JsonObject:
        return require_object(self.document["workload_case"], "workload case")


def load_session_settings(root: Path, path: Path) -> SessionSettings:
    """Read one settings file inside the repository; refuse unknown fields and unreviewed routes."""
    resolved = (root / path).resolve(strict=True)
    if not resolved.is_relative_to(root.resolve(strict=True)):
        raise BenchmarkError("BENCH_SESSION_SETTINGS", "settings file escapes the repository")
    payload = read_regular_file(resolved)
    document = parse_json_bytes(payload, "forward-session settings")
    require_exact_fields(document, _SETTINGS_FIELDS, "forward-session settings")
    if document["schema"] != SETTINGS_SCHEMA:
        raise BenchmarkError("BENCH_SESSION_SETTINGS", "forward-session settings version differs")
    settings = SessionSettings(resolved, sha256_bytes(payload), document, {})
    if not session_route_matches(settings.engine_id, settings.execution):
        raise BenchmarkError(
            "BENCH_SESSION_ROUTE", "settings name a route outside the reviewed session routes"
        )
    require_exact_fields(settings.case, frozenset({"roster_id", "numeric_mode"}), "workload case")
    if settings.engine_id == "python_pytorch":
        _verify_comparison_settings(root, settings)
    require_exact_fields(require_object(document["cell"], "cell"), _CELL_FIELDS, "cell")
    parameters, reference, digests = _measurement_settings(root, document["measurement_settings"])
    document["measurement_parameters"] = parameters
    document["decision_digests"] = digests
    parameters = require_object(document["measurement_parameters"], "measurement parameters")
    if parameters.get("measurement_basis") != SESSION_BASIS:
        raise BenchmarkError("BENCH_SESSION_SETTINGS", "settings must use the session method")
    if "lock_identity" in parameters or "power_profile" in require_object(
        parameters.get("fitness"), "fitness"
    ):
        raise BenchmarkError(
            "BENCH_SESSION_SETTINGS", "machine observations are filled in here, never committed"
        )
    return SessionSettings(resolved, settings.sha256, document, reference)


def _verify_comparison_settings(root: Path, settings: SessionSettings) -> None:
    routes = comparison_anchor_routes(root, ranked_routes=registered_routes(root))
    for route in routes:
        if route.plan_id == settings.plan_id and route.execution_mode == "eager":
            verify_anchor_report_identity(route, {"requested_execution": settings.execution})
            if settings.case["numeric_mode"] == route.compute_dtype:
                return
    raise BenchmarkError("BENCH_SESSION_ROUTE", "settings do not match a declared eager anchor")


def _measurement_settings(root: Path, value: object) -> tuple[JsonObject, JsonObject, JsonObject]:
    if value != MEASUREMENT_SETTINGS_PATH.as_posix():
        raise BenchmarkError("BENCH_SESSION_SETTINGS", "all forward routes use the shared settings")
    path = root / MEASUREMENT_SETTINGS_PATH
    if path.resolve(strict=True) != path.absolute():
        raise BenchmarkError("BENCH_SESSION_SETTINGS", "shared settings cannot traverse a symlink")
    payload = read_regular_file(path)
    document = parse_json_bytes(payload, "shared forward measurement settings")
    require_exact_fields(
        document,
        frozenset(
            {
                "schema",
                "measurement_policy",
                "scenario_policy",
                "inference_cycle_length",
                "timeouts",
                "change",
            }
        ),
        "shared forward settings",
    )
    if document["schema"] != "kamerton.forward-measurement-settings/v1":
        raise BenchmarkError(
            "BENCH_SESSION_SETTINGS", "shared measurement settings version differs"
        )
    if document["measurement_policy"] != "MEAS-001" or document["scenario_policy"] != "SCEN-001":
        raise BenchmarkError("BENCH_SESSION_SETTINGS", "shared settings must reference MEAS/SCEN")
    digests: JsonObject = {
        name: sha256_bytes(read_regular_file(root / "spec/decisions" / f"{name}.json"))
        for name in ("MEAS-001", "SCEN-001")
    }
    parameters = forward_session_parameters(
        authenticated_meas(root, digests),
        inference_cycle_length=document["inference_cycle_length"],
        change=require_object(document["change"], "change"),
        timeouts=document["timeouts"],
    )
    validate_time_budget(parameters)
    return (
        parameters,
        {
            "path": MEASUREMENT_SETTINGS_PATH.as_posix(),
            "byte_count": len(payload),
            "sha256": sha256_bytes(payload),
        },
        digests,
    )


def build_plan_document(
    settings: SessionSettings,
    binding: JsonObject,
    workload: JsonObject,
    machine: JsonObject,
    *,
    profile_id: str | None = None,
) -> JsonObject:
    """The plan reader's own format: one session cell, the settings and this machine."""
    parameters = deepcopy(require_object(settings.document["measurement_parameters"], "settings"))
    parameters["lock_identity"] = machine["lock_identity"]
    fitness = require_object(parameters["fitness"], "fitness")
    fitness["power_profile"] = machine["power_profile"]
    attach_fitness_overrides(fitness, machine)
    case = settings.case
    plan_id = plan_identity(settings.plan_id, profile_id)
    cell: JsonObject = {
        **deepcopy(require_object(settings.document["cell"], "cell")),
        "cell_id": plan_id,
        "engine_id": settings.engine_id,
        "backend_id": settings.execution["backend_id"],
        "profile_id": profile_id or f"{case['roster_id']}-{case['numeric_mode']}-forward-session",
        "operation": "forward",
        "phase_id": SESSION_BASIS,
        "requested_execution": deepcopy(settings.execution),
        "training_profile": workload,
        "route_binding": binding,
    }
    return {
        "schema": "kamerton.benchmark-plan/v1",
        "plan_id": plan_id,
        "run_mode": "development",
        "report_kind": "benchmark",
        "publication_eligible": False,
        "decision_digests": deepcopy(require_object(settings.document["decision_digests"], "ids")),
        "cells": [cell],
        "measurement_parameters": parameters,
    }
