"""Closed development plan and execution-identity models."""

from __future__ import annotations

import re
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

from .forward_session.parameters import is_session, require_session_cells
from .jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    read_regular_file,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_sha256,
    require_string,
    sha256_bytes,
    sha256_file,
    validate_relative_path,
)
from .measurement.measurement_parameters import (
    authenticated_meas,
    parse_cell_phase,
    records_only,
    validate_measurement_parameters,
    validate_selected_measurement_parameters,
)
from .measurement.measurement_timeouts import explicit_timeout_seconds
from .runtime.route_inputs import validate_route_references
from .storage.queue_control import (
    QUEUE_SCHEMA,
    find_queue_cell,
    find_queue_job,
    find_queue_request,
    queue_attempt_id,
    queue_identifier,
    validate_queue,
)

WORKER_RESPONSE_SCHEMA = "kamerton.benchmark-worker-response/v1"
TRAIN_SCOPE = "host_clock_ordinary_invocation_through_final_artifact_consumption"
PLAN_SCHEMA = "kamerton.benchmark-plan/v1"
DIAGNOSTIC_WORKLOAD_SCHEMA = "kamerton.benchmark-diagnostic-workload/v1"
MEAS_DECISION_PATH = "spec/decisions/MEAS-001.json"
SCEN_DECISION_PATH = "spec/decisions/SCEN-001.json"


def is_builtin_smoke(descriptor: JsonObject) -> bool:
    return descriptor.get("schema") == DIAGNOSTIC_WORKLOAD_SCHEMA or "diagnostic_id" in descriptor


def measured_timing_scope(operation: str) -> str:
    capability_scope = "host_clock_process_launch_through_exit_including_artifact_io"
    return capability_scope if operation == "capabilities" else TRAIN_SCOPE


_PLAN_FIELDS = frozenset(
    {
        "schema",
        "plan_id",
        "run_mode",
        "report_kind",
        "publication_eligible",
        "decision_digests",
        "measurement_parameters",
        "cells",
    }
)
_CELL_FIELDS = frozenset(
    {
        "cell_id",
        "engine_id",
        "backend_id",
        "profile_id",
        "phase_id",
        "operation",
        "requested_execution",
        "estimated_memory_bytes",
        "timeout_seconds",
        "iteration_batch_size",
        "training_profile",
        "route_binding",
    }
)
_EXECUTION_FIELDS = frozenset(
    {
        "engine_id",
        "backend_id",
        "provider_id",
        "configuration_id",
        "target_id",
        "device_id",
        "master_dtype",
        "compute_dtype",
        "accumulation_dtype",
        "storage_dtype",
        "materialization_permission",
    }
)
_IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}\Z", flags=re.ASCII)


@dataclass(frozen=True, slots=True)
class BenchmarkCell:
    cell_id: str
    engine_id: str
    backend_id: str
    profile_id: str
    phase_id: str
    operation: str
    requested_execution: JsonObject
    estimated_memory_bytes: int
    timeout_seconds: int
    iteration_batch_size: int
    training_profile: JsonObject | None = None
    route_binding: JsonObject | None = None
    build_timeout_seconds: int | None = None
    preparation_timeout_seconds: int | None = None

    @property
    def effective_build_timeout_seconds(self) -> int:
        return (
            self.timeout_seconds
            if self.build_timeout_seconds is None
            else self.build_timeout_seconds
        )

    @property
    def effective_preparation_timeout_seconds(self) -> int:
        return (
            self.timeout_seconds
            if self.preparation_timeout_seconds is None
            else self.preparation_timeout_seconds
        )


@dataclass(frozen=True, slots=True)
class BenchmarkPlan:
    plan_id: str
    run_mode: str
    report_kind: str
    decision_digests: JsonObject
    cells: tuple[BenchmarkCell, ...]
    source_path: str
    source_byte_count: int
    source_sha256: str
    measurement_parameters: JsonObject
    label: str | None = None


def is_measured_job(plan: BenchmarkPlan) -> bool:
    """Only benchmark plans measure, with all explicit measurement parameters mandatory."""
    return plan.report_kind == "benchmark"


def load_plan(repository_root: Path, plan_path: Path) -> BenchmarkPlan:
    """Load a closed benchmark plan and verify its protected-decision bindings."""

    root = repository_root.resolve(strict=True)
    resolved_plan = _resolve_repository_file(root, plan_path)
    serialized = read_regular_file(resolved_plan)
    document = load_json(resolved_plan, "benchmark plan")
    canonical = canonical_json_bytes(document)
    if serialized not in {canonical, canonical + b"\n"}:
        raise BenchmarkError("BENCH_JSON_CANONICAL", "benchmark plan is not canonical JSON")
    label = require_string(document["label"], "plan label") if "label" in document else None
    fields = _PLAN_FIELDS | ({"label"} & document.keys())
    require_exact_fields(document, fields, "benchmark plan")
    if require_string(document["schema"], "plan schema") != PLAN_SCHEMA:
        raise BenchmarkError("BENCH_PLAN_SCHEMA", "benchmark plan schema is unsupported")
    if document["publication_eligible"] is not False:
        raise BenchmarkError("BENCH_PLAN_PUBLICATION", "development plan must be nonpublishable")
    run_mode = require_string(document["run_mode"], "run_mode")
    if run_mode != "development":
        raise BenchmarkError("BENCH_RUN_MODE", "development plans execute development mode only")
    report_kind = require_string(document["report_kind"], "report_kind")
    if report_kind not in {"benchmark", "correctness", "build"}:
        raise BenchmarkError("BENCH_PLAN_KIND", "report_kind is not supported by this plan schema")
    plan_id = _identifier(document["plan_id"], "plan_id")
    decisions = _parse_decision_digests(document["decision_digests"])
    _verify_decisions(root, decisions)
    parameters = validate_measurement_parameters(document["measurement_parameters"])
    _validate_measurement_mode(root, decisions, parameters, report_kind)
    inference = is_session(parameters)
    cells = _parse_cells(document["cells"], inference=inference, parameters=parameters)
    require_session_cells(parameters, cells)
    _require_native_intent_capabilities(parameters, cells, report_kind)
    if any((cell.operation == "forward") != inference for cell in cells):
        raise BenchmarkError("BENCH_MEAS_PHASE", "training and inference require separate plans")
    import_module(__package__ + ".measurement.measurement_work").validate_diagnostic_scope(
        root, cells
    )
    relative_path = resolved_plan.relative_to(root).as_posix()
    return BenchmarkPlan(
        plan_id,
        run_mode,
        report_kind,
        decisions,
        cells,
        relative_path,
        len(serialized),
        sha256_bytes(serialized),
        parameters,
        label,
    )


def _validate_measurement_mode(
    root: Path, decisions: JsonObject, parameters: JsonObject, kind: str
) -> None:
    if records_only(parameters) and kind != "benchmark":
        raise BenchmarkError("BENCH_MEAS_MODE", "state records require a diagnostic measurement")
    if kind == "benchmark":
        validate_selected_measurement_parameters(parameters, authenticated_meas(root, decisions))


def plan_projection(plan: BenchmarkPlan) -> JsonObject:
    """Return the bounded public plan view rendered by the command envelope."""

    cells: list[JsonValue] = [
        {
            "backend_id": cell.backend_id,
            "cell_id": cell.cell_id,
            "engine_id": cell.engine_id,
            "estimated_memory_bytes": cell.estimated_memory_bytes,
            "operation": cell.operation,
            "phase_id": cell.phase_id,
            "profile_id": cell.profile_id,
            "resource_expectation_status": (
                "not_authenticated_development_plan_hint_diagnostic_only"
            ),
        }
        for cell in plan.cells
    ]
    return {
        "kind": "plan",
        **({"label": plan.label} if plan.label is not None else {}),
        "cells": cells,
        "plan_id": plan.plan_id,
        "plan_sha256": plan.source_sha256,
        "publication_eligible": False,
        "run_mode": plan.run_mode,
    }


def _parse_cells(
    value: JsonValue,
    *,
    inference: bool,
    parameters: JsonObject,
) -> tuple[BenchmarkCell, ...]:
    rows = require_array(value, "cells")
    if not rows:
        raise BenchmarkError("BENCH_PLAN_EMPTY", "benchmark plan must contain a cell")
    cells: list[BenchmarkCell] = []
    seen: set[str] = set()
    for row_index, value_row in enumerate(rows):
        document = require_object(value_row, f"cell {row_index}")
        require_exact_fields(document, _CELL_FIELDS, f"cell {row_index}")
        cell = _parse_cell(document, inference=inference, parameters=parameters)
        if cell.cell_id in seen:
            raise BenchmarkError("BENCH_CELL_ID", "cell identities must be unique")
        seen.add(cell.cell_id)
        cells.append(cell)
    return tuple(cells)


def _require_native_intent_capabilities(
    parameters: JsonObject, cells: tuple[BenchmarkCell, ...], report_kind: str
) -> None:
    """A native build intent is timed only by session sampling; an untimed check may name it."""
    if not any(
        "build_intent" in require_object(cell.route_binding, "route")
        for cell in cells
        if cell.route_binding is not None
    ):
        return
    if report_kind != "correctness" and not (
        is_session(parameters)
        or parameters.get("measurement_basis") == "ordinary_train_session_completed_work_v1"
    ):
        raise BenchmarkError("BENCH_SESSION_SCOPE", "native build intent requires session sampling")


def validate_execution_identity(execution: JsonObject) -> None:
    """Validate the single closed execution identity, without a repeatability switch."""
    require_exact_fields(execution, _EXECUTION_FIELDS, "requested_execution")
    for field_name, field_value in execution.items():
        require_string(field_value, f"requested_execution.{field_name}")


def _parse_cell(
    document: JsonObject,
    *,
    inference: bool,
    parameters: JsonObject,
) -> BenchmarkCell:
    execution = require_object(document["requested_execution"], "requested_execution")
    validate_execution_identity(execution)
    engine_id = _identifier(document["engine_id"], "engine_id")
    backend_id = _identifier(document["backend_id"], "backend_id")
    if execution["engine_id"] != engine_id or execution["backend_id"] != backend_id:
        raise BenchmarkError("BENCH_EXECUTION_IDENTITY", "cell and execution identity differ")
    operation, phase_id = parse_cell_phase(document, inference=inference)
    profile = require_object(document["training_profile"], "profile")
    validate_route_references(
        require_object(document["route_binding"], "route"),
        engine=engine_id,
        operation=operation,
        phase=phase_id,
    )
    require_exact_fields(profile, frozenset({"path", "byte_count", "sha256"}), "profile")
    validate_relative_path(require_string(profile["path"], "profile path"), "profile path")
    timeout = require_integer(document["timeout_seconds"], 1, 3600, "timeout_seconds")
    has_timeouts = "timeouts" in parameters
    return BenchmarkCell(
        _identifier(document["cell_id"], "cell_id"),
        engine_id,
        backend_id,
        _identifier(document["profile_id"], "profile_id"),
        phase_id,
        operation,
        dict(execution),
        require_integer(document["estimated_memory_bytes"], 1, 1 << 50, "estimated_memory_bytes"),
        timeout,
        require_integer(document["iteration_batch_size"], 1, 1, "iteration_batch_size"),
        profile,
        require_object(document["route_binding"], "route"),
        explicit_timeout_seconds(parameters, "build_timeout_seconds") if has_timeouts else None,
        explicit_timeout_seconds(parameters, "preparation_timeout_seconds")
        if has_timeouts
        else None,
    )


def _parse_decision_digests(value: JsonValue) -> JsonObject:
    document = require_object(value, "decision_digests")
    require_exact_fields(document, frozenset({"MEAS-001", "SCEN-001"}), "decision digests")
    for decision_id, digest_value in document.items():
        require_sha256(digest_value, decision_id, error_code="BENCH_DECISION_DIGEST")
    return dict(document)


def _verify_decisions(repository_root: Path, decisions: JsonObject) -> None:
    expected_paths = {"MEAS-001": MEAS_DECISION_PATH, "SCEN-001": SCEN_DECISION_PATH}
    for decision_id, relative_path in expected_paths.items():
        actual = sha256_file(repository_root / relative_path)
        if decisions[decision_id] != actual:
            raise BenchmarkError(
                "BENCH_DECISION_DRIFT", f"{decision_id} differs from the plan binding"
            )


def _resolve_repository_file(repository_root: Path, supplied: Path) -> Path:
    candidate = supplied if supplied.is_absolute() else repository_root / supplied
    try:
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(repository_root)
    except (OSError, ValueError) as caught_error:
        raise BenchmarkError(
            "BENCH_PLAN_PATH", "plan path escapes or is unavailable"
        ) from caught_error
    if candidate.is_symlink() or not resolved.is_file():
        raise BenchmarkError("BENCH_PLAN_PATH", "plan path must be a regular repository file")
    return resolved


def _identifier(value: JsonValue, description: str) -> str:
    result = require_string(value, description)
    if _IDENTIFIER.fullmatch(result) is None:
        raise BenchmarkError("BENCH_IDENTIFIER", f"{description} is not canonical")
    return result


__all__ = [
    "QUEUE_SCHEMA",
    "BenchmarkCell",
    "BenchmarkPlan",
    "find_queue_cell",
    "find_queue_job",
    "find_queue_request",
    "load_plan",
    "plan_projection",
    "queue_attempt_id",
    "queue_identifier",
    "validate_queue",
]
