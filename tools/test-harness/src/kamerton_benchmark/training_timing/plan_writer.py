"""Runnable training timing plans for every registered route, with each route's admission.

Training counterpart of forward_session/plan_preparation.py: writes one MEAS-001 plan per
selected route/profile and records every route in training-plans.json (admitted with its plan,
or not admitted with structured refusal evidence). Output folders are created once and never
rewritten; engines launch only when missing runtime observations are requested.
"""

from __future__ import annotations

import importlib
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

from ..adaptive.adaptive_parameters import MAXIMUM_ORDINARY_TRAIN_STEPS
from ..comparison.timing_routes import discover_timing_routes
from ..forward_session.route_outputs import require_current_build
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_integer,
    require_object,
    require_string,
)
from ..learning.route_cells import PlanPreparationOptions, build_route_binding
from ..learning.route_discovery import (
    TRAIN_PHASE,
    LearningRouteDescriptor,
    decision_digests,
    resolve_power_profile,
    select_learning_routes,
    selected_train_parameters_from_policy,
    single_route_cell,
)
from ..learning.settings import resolve_output_directory
from ..machine.machine_identity import (
    observe_machine_identity,
    verified_checkout_source_commit,
)
from ..measurement.fitness_plan_overrides import (
    attach_fitness_overrides,
    record_requested_overrides,
)
from ..measurement.measurement_work import preflight_measurement
from ..models import load_plan
from ..runtime.runtime_identity import source_identity
from ..storage.artifacts import file_record
from ..storage.store import FileStore
from ..time_budget.measurement_selection import authenticated_meas, train_session_parameters
from ..time_budget.time_budget_core import MAXIMUM_ANSWER_WAIT_LIMIT_SECONDS
from ..time_budget.train_sequence_inputs import train_cycle_steps
from ..time_budget.training_cycle_inputs import TrainingInputLimits
from ..train_session.parameters import TrainTimeBudget
from . import (
    ADMITTED,
    INDEX_NAME,
    INDEX_SCHEMA,
    NOT_ADMITTED,
    NOT_ATTEMPTED_AT_THIS_SIZE,
    NOT_SELECTED,
    TRAIN_SESSION_LABEL,
    plan_identity,
)
from .forward_skip import (
    FORWARD_SKIP_ROW_TEXT,
    ForwardConditionSpec,
    build_forward_pass_condition,
    resolve_forward_pass_condition,
)
from .training_profiles import TrainingProfile, release_training_profiles


@dataclass(frozen=True, slots=True)
class TrainingPlanOptions:
    """Where the plans go, the route binding options and any changed fitness checks."""

    output_directory: Path
    binding: PlanPreparationOptions
    # Machine fitness checks changed for these plans (name to number or off); never publishable.
    fitness_overrides: tuple[str, ...] = ()
    # A shorter per-point scored-RUN budget for a trial, recorded in each plan as a stated change.
    scored_run_budget_seconds: int | None = None
    # Override for READY and FINISH answer wait limit (default 3600 s); non-default is recorded.
    answer_wait_limit_seconds: int | None = None
    # Optional same-run forward summaries for staged training plans written after forward points.
    forward_summaries: tuple[Path, ...] = ()


def prepare_training_plans(
    repository_root: Path, history: FileStore, options: TrainingPlanOptions
) -> JsonObject:
    """Write every training plan and the complete admission table; return the table's record."""
    root = repository_root.resolve(strict=True)
    output = resolve_output_directory(root, options.output_directory)
    # Every input is checked before the folder exists, so a refused request leaves nothing behind.
    profiles = release_training_profiles(root)
    digests = decision_digests(root)
    policy = authenticated_meas(root, digests)
    resolved_options, input_limits = _preflight_plan_options(policy, options)
    selector = options.binding.route_selector
    routes = discover_timing_routes(root, (selector,) if selector is not None else ())
    selected = select_learning_routes(routes, options.binding.route_selector)
    try:
        output.mkdir(parents=True)
    except FileExistsError as error:
        raise BenchmarkError(
            "BENCH_TRAINING_PLANS",
            f"{output.relative_to(root)} exists; prepared training plans are never rewritten",
        ) from error
    with closing(FileStore(output)) as store:
        workloads = {
            profile.point_id: _write_workload(root, store, output, profile, input_limits)
            for profile in profiles
        }
        plan = _PlanContext(
            root, output, store, history, digests, policy, resolved_options, workloads
        )
        rows: list[JsonValue] = [
            _route_row(plan, route, profiles, options.binding)
            if route in selected
            else _unselected_row(route, profiles)
            for route in routes
        ]
        statuses = [
            require_object(point, "point")["status"]
            for row in rows
            for point in require_array(require_object(row, "route")["points"], "points")
        ]
        not_attempted_count = statuses.count(NOT_ATTEMPTED_AT_THIS_SIZE)
        index: JsonObject = {
            "schema": INDEX_SCHEMA,
            "label": TRAIN_SESSION_LABEL,
            "measurement_basis": TRAIN_PHASE,
            "decision_digests": digests,
            "profiles": [_profile_row(profile, workloads) for profile in profiles],
            "routes": rows,
            "admitted_count": statuses.count(ADMITTED),
            "not_admitted_count": len(statuses) - statuses.count(ADMITTED),
            **(
                {"not_attempted_at_this_size_count": not_attempted_count}
                if not_attempted_count
                else {}
            ),
        }
        store.create_once_json(store.root / INDEX_NAME, index)
    return {
        "kind": "training_plans",
        "label": TRAIN_SESSION_LABEL,
        **file_record(root, output / INDEX_NAME),
        "admitted_count": index["admitted_count"],
        "not_admitted_count": index["not_admitted_count"],
        **(
            {"not_attempted_at_this_size_count": not_attempted_count} if not_attempted_count else {}
        ),
    }


def _preflight_plan_options(
    policy: JsonObject, options: TrainingPlanOptions
) -> tuple[TrainingPlanOptions, TrainingInputLimits]:
    """Validate lock, MEAS-001 budget once via TrainTimeBudget, overrides, and power profile."""
    binding = options.binding
    if not binding.lock_path.is_absolute() or ".." in binding.lock_path.parts:
        raise BenchmarkError("BENCH_MEASUREMENT_LOCK", "machine lock must be a clean absolute path")
    budget = TrainTimeBudget.from_parameters(
        train_session_parameters(policy, train_cycle_length=1, change=None)
    )
    scored_budget = budget.scored_run_budget_seconds
    if options.scored_run_budget_seconds is not None:
        require_integer(
            options.scored_run_budget_seconds, 1, scored_budget, "trial scored-run budget"
        )
    if options.answer_wait_limit_seconds is not None:
        require_integer(
            options.answer_wait_limit_seconds,
            1,
            MAXIMUM_ANSWER_WAIT_LIMIT_SECONDS,
            "answer wait limit",
        )
    record_requested_overrides({"machine": {}}, options.fitness_overrides)
    limits = TrainingInputLimits(
        byte_limit=budget.train_input_byte_limit,
        file_limit=budget.train_input_file_limit,
    )
    if binding.power_profile is not None:
        return options, limits
    power_profile = resolve_power_profile(None)
    return replace(options, binding=replace(binding, power_profile=power_profile)), limits


def training_measurement_parameters(
    policy: JsonObject,
    options: TrainingPlanOptions,
    *,
    train_cycle_length: int,
) -> JsonObject:
    """The selected ordinary_train_session_completed_work_v1 parameters from MEAS-001."""
    binding = options.binding
    parameters = selected_train_parameters_from_policy(
        policy,
        binding.lock_path,
        binding.power_profile,
        train_cycle_length=train_cycle_length,
    )
    budget = require_object(parameters["session_time_budget"], "selected time budget")
    scored_budget = require_integer(
        budget["scored_run_budget_seconds"], 1, 1 << 31, "scored run budget seconds"
    )
    default_wait = require_integer(
        budget["answer_wait_limit_seconds"],
        1,
        MAXIMUM_ANSWER_WAIT_LIMIT_SECONDS,
        "answer wait limit",
    )
    changes: list[str] = []
    if options.scored_run_budget_seconds is not None:
        shortened = require_integer(
            options.scored_run_budget_seconds, 1, scored_budget, "trial scored-run budget"
        )
        budget["scored_run_budget_seconds"] = shortened
        changes.append(
            f"scored-run budget of {shortened} s for a trial, "
            f"instead of the training scored-run budget of {scored_budget} s"
        )
    if options.answer_wait_limit_seconds is not None:
        wait_limit = require_integer(
            options.answer_wait_limit_seconds,
            1,
            MAXIMUM_ANSWER_WAIT_LIMIT_SECONDS,
            "answer wait limit",
        )
        budget["answer_wait_limit_seconds"] = wait_limit
        if wait_limit != default_wait:
            changes.append(
                f"engine answer wait limit of {wait_limit} s for READY and FINISH, "
                f"instead of the default {default_wait} s"
            )
    if changes:
        budget["change"] = {"kind": "plan", "description": "; ".join(changes)}
    machine: JsonObject = {}
    record_requested_overrides({"machine": machine}, options.fitness_overrides)
    attach_fitness_overrides(require_object(parameters["fitness"], "fitness"), machine)
    return parameters


@dataclass(frozen=True, slots=True)
class _PlanContext:
    root: Path
    output: Path
    store: FileStore
    history: FileStore
    digests: JsonObject
    policy: JsonObject
    options: TrainingPlanOptions
    workloads: dict[str, JsonObject]


def _write_workload(
    root: Path,
    store: FileStore,
    output: Path,
    profile: TrainingProfile,
    limits: TrainingInputLimits,
) -> JsonObject:
    # Loaded on use, as plan preparation does, so the command line does not import the canonical
    # reference until plans are written. Materializes the 2,045-step ordered cyclic training
    # workload under the authenticated MEAS-001 input byte and file limits; train_cycle_length K
    # is derived from its distinct cyclic pairs.
    materializer = importlib.import_module("..forward_session.workload_profile", __package__)
    directory = (output / "workloads" / profile.point_id).relative_to(root)
    return cast(
        JsonObject,
        materializer.materialize_workload_profile(
            root,
            store,
            directory,
            replace(profile.workload, training_limits=limits),
            step_count=MAXIMUM_ORDINARY_TRAIN_STEPS,
        ),
    )


def _profile_row(profile: TrainingProfile, workloads: dict[str, JsonObject]) -> JsonObject:
    return {
        "point_id": profile.point_id,
        "network_id": profile.workload.network_id,
        "batch_size": profile.workload.batch_size,
        "optimizer_variant": profile.optimizer_variant,
        "profile": profile.reference,
        "workload": workloads[profile.point_id],
    }


def _route_fields(route: LearningRouteDescriptor) -> JsonObject:
    return {
        "route_id": route.route_id,
        "name": route.display_name,
        "device": route.device,
        "engine_id": route.engine_id,
        "backend_id": route.backend_id,
    }


def _point(
    point_id: str,
    status: str,
    reason: str | None,
    plan: JsonValue = None,
    *,
    extra: JsonObject | None = None,
) -> JsonObject:
    row: JsonObject = {"point_id": point_id, "status": status, "reason": reason, "plan": plan}
    if extra:
        row.update(extra)
    return row


def _unselected_row(
    route: LearningRouteDescriptor, profiles: tuple[TrainingProfile, ...]
) -> JsonObject:
    reason = "not selected for this preparation"
    return {
        **_route_fields(route),
        "points": [_point(profile.point_id, NOT_SELECTED, reason) for profile in profiles],
    }


def _not_admitted_point(point_id: str, error: BenchmarkError) -> JsonObject:
    extra: JsonObject = {"error_code": error.code}
    if error.exit_status is not None:
        extra["exit_status"] = error.exit_status
    if error.has_valid_failed_report:
        extra["has_valid_failed_report"] = True
    return _point(point_id, NOT_ADMITTED, f"{error.code}: {error}", extra=extra)


def _route_row(
    plan: _PlanContext,
    route: LearningRouteDescriptor,
    profiles: tuple[TrainingProfile, ...],
    options: PlanPreparationOptions,
) -> JsonObject:
    """Bind the route once; a refusal there applies to every point, with its reason."""
    try:
        binding = build_route_binding(plan.root, plan.output, route, options)
        identity = source_identity(plan.root, engine_id=route.engine_id)
        source_commit = verified_checkout_source_commit(plan.root, route.engine_id, identity)
        if "build_outputs" in binding:
            tree = require_string(identity["source_tree"], "tree")
            outputs = require_array(binding["build_outputs"], "build outputs")
            require_current_build(
                plan.root, route.engine_id, tree, [require_object(row, "output") for row in outputs]
            )
    except BenchmarkError as error:
        points = [_not_admitted_point(profile.point_id, error) for profile in profiles]
        return {**_route_fields(route), "points": cast(list[JsonValue], points)}
    raw_gpu = binding.get("gpu_device_path")
    gpu_path = raw_gpu if isinstance(raw_gpu, str) and raw_gpu else None
    machine_identity = observe_machine_identity(gpu_path)
    return {
        **_route_fields(route),
        "points": [
            _point_plan(plan, route, binding, profile, (source_commit, machine_identity))
            for profile in profiles
        ],
    }


def _point_plan(
    plan: _PlanContext,
    route: LearningRouteDescriptor,
    binding: JsonObject,
    profile: TrainingProfile,
    run_identity: tuple[str, JsonObject],
) -> JsonObject:
    """Write one point's plan and preflight it; a refusal makes the point not admitted."""
    source_commit, machine_identity = run_identity
    condition = build_forward_pass_condition(
        plan.policy,
        ForwardConditionSpec(
            route_id=route.route_id,
            forward_plan_id=route.template_path.stem,
            profile=profile,
            source_commit=source_commit,
            machine_identity=machine_identity,
        ),
    )
    extra: JsonObject = {"forward_pass_condition": condition}
    if plan.options.forward_summaries:
        resolution = resolve_forward_pass_condition(
            plan.root, condition, plan.options.forward_summaries
        )
        if resolution.decision == "skip_training":
            extra["forward_evidence"] = resolution.forward_evidence
            return _point(
                profile.point_id,
                NOT_ATTEMPTED_AT_THIS_SIZE,
                FORWARD_SKIP_ROW_TEXT,
                None,
                extra=extra,
            )
        extra["forward_comparison"] = resolution.forward_comparison
    identity = plan_identity(route.route_id, profile.point_id)
    workload_ref = plan.workloads[profile.point_id]
    workload_doc = load_json(
        plan.root / require_string(workload_ref["path"], "workload path"), "materialized workload"
    )
    point_parameters = training_measurement_parameters(
        plan.policy,
        plan.options,
        train_cycle_length=len(train_cycle_steps(workload_doc)),
    )
    document: JsonObject = {
        "schema": "kamerton.benchmark-plan/v1",
        "label": TRAIN_SESSION_LABEL,
        "plan_id": identity,
        "run_mode": "development",
        "report_kind": "benchmark",
        "publication_eligible": False,
        "decision_digests": plan.digests,
        "cells": [single_route_cell(route, (identity, profile.point_id), workload_ref, binding)],
        "measurement_parameters": point_parameters,
    }
    name = f"{identity}.json"
    plan.store.create_once_bytes(
        plan.store.create_directory(Path("plans")) / name, canonical_json_bytes(document)
    )
    path = plan.output / "plans" / name
    try:
        loaded = load_plan(plan.root, path)
        preflight_measurement(plan.root, loaded, loaded.cells[0], plan.history)
    except BenchmarkError as error:
        return _not_admitted_point(profile.point_id, error)
    return _point(profile.point_id, ADMITTED, None, file_record(plan.root, path), extra=extra)


__all__ = [
    "TrainingPlanOptions",
    "prepare_training_plans",
]
