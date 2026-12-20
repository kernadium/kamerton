"""Explicit dataset, preparation and learning-check commands."""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ..jsonio import BenchmarkError, JsonObject, require_object
from ..machine.readiness import observe_readiness
from ..measurement.measurement_routes import preflight_route_rocm, prepare_measurement_route
from ..measurement.measurement_work import StorageContext
from ..models import load_plan, plan_projection
from ..runtime.registered_runtime import bound_shell_identity
from ..storage.queue_authority import MACHINE_LOCK_ENV, machine_lock
from ..storage.queue_control import queue_identifier
from ..storage.store import FileStore
from ..supervision.worker import LaunchBinding, WorkerClient
from .check import LearningInvocation, prepared_route_check, run_learning_check
from .datasets import DEFAULT_DATASET, download_dataset
from .task import LearningTask, load_task

if TYPE_CHECKING:
    from .route_cells import PlanPreparationOptions, PreparedLearningPlan
    from .task_generation import PreparedLearningTask

type _Finish = Callable[..., None]
_OPTIMIZER_CHOICES = ("adamw32", "hybrid_blockwise_adamw8bit")

__all__ = ["LearningTask", "load_task", "register_learning_commands"]


@dataclass(frozen=True, slots=True)
class _ExecutionTarget:
    plan_path: Path
    cell_id: str
    task_path: Path
    run_id: str
    lock_path: Path | None


def register_learning_commands(parser: argparse.ArgumentParser, finish: _Finish) -> None:
    """Register dataset caching, explicit check, prepare and run subcommands."""
    commands = parser.add_subparsers(dest="learning_command")
    download = commands.add_parser(
        "download", help="explicitly fetch and cache one named learning dataset"
    )
    download.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help="registered learning dataset name (default: fashion_mnist)",
    )
    download.add_argument("--cache", required=True, type=Path)
    finish(download, "learning.download", _download)

    check = commands.add_parser(
        "check",
        help=(
            "explicitly train and evaluate an authenticated task. "
            "Standalone output is diagnostic, not a benchmark result."
        ),
    )
    check.add_argument("--plan", required=True, type=Path)
    check.add_argument("--cell", required=True)
    check.add_argument("--task", required=True, type=Path)
    check.add_argument("--run-id", required=True)
    check.add_argument("--lock", type=Path)
    finish(check, "learning.check", _check)

    prepare = commands.add_parser(
        "prepare", help="generate canonical named-dataset learning task and route correctness plan"
    )
    _add_task_arguments(prepare)
    route_group = prepare.add_mutually_exclusive_group()
    route_group.add_argument("--route", help="select one registered route")
    route_group.add_argument(
        "--all-routes", action="store_true", help="prepare all 19 registered routes"
    )
    prepare.add_argument(
        "--observe-runtime",
        action="store_true",
        help="run existing runtime observations under lock when not yet cached",
    )
    finish(prepare, "plan", _prepare)

    run = commands.add_parser(
        "run",
        help=(
            "prepare and run one route learning check in one command. "
            "Standalone output is diagnostic, not a benchmark result."
        ),
    )
    run.add_argument("--route", required=True, help="registered route to prepare and check")
    _add_task_arguments(run)
    run.add_argument("--run-id", required=True)
    finish(run, "learning.check", _run)


def _add_task_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset",
        default=None,
        help="named learning dataset entry in learning-task settings (default: settings default)",
    )
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument(
        "--optimizer",
        choices=list(_OPTIMIZER_CHOICES),
        default=None,
        help="optimizer recipe variant (default: adamw32)",
    )
    parser.add_argument("--output-directory", type=Path, default=None)
    parser.add_argument("--lock", type=Path, default=None)
    parser.add_argument("--gpu-device-path", type=Path, default=None)
    parser.add_argument("--runtime-observation", type=Path, default=None)
    parser.add_argument("--settings", type=Path, default=None)


def _resolve_lock_path(supplied: Path | None) -> Path:
    raw = os.environ.get(MACHINE_LOCK_ENV) if supplied is None else os.fspath(supplied)
    if raw is None or not Path(raw).is_absolute():
        raise BenchmarkError(
            "BENCH_MEASUREMENT_LOCK",
            f"{MACHINE_LOCK_ENV} or --lock must name a shared absolute lock path",
        )
    return Path(raw)


def _download(arguments: argparse.Namespace, _root: Path, _store: FileStore) -> JsonObject:
    return download_dataset(arguments.dataset, arguments.cache.absolute())


def _prepare_task_and_plan(
    root: Path,
    arguments: argparse.Namespace,
    lock_path: Path,
    *,
    route_selector: str | None,
    observe_runtime: bool,
) -> tuple[PreparedLearningTask, PreparedLearningPlan]:
    generation = import_module(__package__ + ".task_generation")
    cells = import_module(__package__ + ".route_cells")
    generation_options = generation.TaskGenerationOptions(
        dataset=arguments.dataset,
        optimizer_variant=arguments.optimizer,
        output_directory=arguments.output_directory,
        settings_path=arguments.settings,
    )
    prepared_task = cast(
        "PreparedLearningTask",
        generation.prepare_learning_task(
            root,
            arguments.cache.absolute(),
            options=generation_options,
        ),
    )
    options = cast(
        "PlanPreparationOptions",
        cells.PlanPreparationOptions(
            route_selector=route_selector,
            lock_path=lock_path,
            gpu_device_path=arguments.gpu_device_path,
            runtime_observation=arguments.runtime_observation,
            observe_runtime=observe_runtime,
        ),
    )
    prepared_plan = cast(
        "PreparedLearningPlan",
        cells.prepare_learning_plan(root, prepared_task, options=options),
    )
    return prepared_task, prepared_plan


def _execute_check(root: Path, store: FileStore, target: _ExecutionTarget) -> JsonObject:
    plan = load_plan(root, target.plan_path)
    cells = [cell for cell in plan.cells if cell.cell_id == target.cell_id]
    if len(cells) != 1:
        raise BenchmarkError("BENCH_LEARNING_TASK", "select exactly one existing plan cell")
    cell = cells[0]
    preflight_route_rocm(root, cell, standalone_supported=False)
    task = load_task(
        target.task_path if target.task_path.is_absolute() else root / target.task_path
    )
    run_id = queue_identifier(target.run_id, "learning run identifier")
    with store.runner_authority(), machine_lock(target.lock_path):
        bundle = store.create_work_directory(run_id, cell.cell_id)
        store.create_once_json(
            bundle / "readiness.json",
            observe_readiness(estimated_memory_bytes=cell.estimated_memory_bytes),
        )
        prep_timeout = cell.effective_preparation_timeout_seconds
        route = prepare_measurement_route(
            root,
            cell,
            bundle / "build-logs",
            measured=False,
            storage_owner=store,
        )
        try:
            store.create_once_json(bundle / "binding.json", route.binding)
            launch = LaunchBinding(
                cell.engine_id,
                route.argv,
                route.environment,
                bound_shell_identity(
                    require_object(route.binding["build_configuration"], "build configuration")
                ),
            )
            with WorkerClient.for_route(
                route.executable_fd, route.executable_sha256, bundle, launch
            ) as worker:
                result = run_learning_check(
                    LearningInvocation(
                        root,
                        StorageContext(store, bundle),
                        cell,
                        worker,
                        route.binding,
                        prepared_route_check(root, route.binding, store, prep_timeout),
                    ),
                    task,
                )
        finally:
            os.close(route.executable_fd)
    return {"result": result, "bundle": str(bundle), "training_qualification": False}


def _check(arguments: argparse.Namespace, root: Path, store: FileStore) -> JsonObject:
    return _execute_check(
        root,
        store,
        _ExecutionTarget(
            plan_path=arguments.plan,
            cell_id=arguments.cell,
            task_path=arguments.task,
            run_id=arguments.run_id,
            lock_path=arguments.lock,
        ),
    )


def _prepare(arguments: argparse.Namespace, root: Path, _store: FileStore) -> JsonObject:
    lock_path = _resolve_lock_path(arguments.lock)
    route_selector = None if arguments.all_routes or arguments.route is None else arguments.route
    _prepared_task, prepared_plan = _prepare_task_and_plan(
        root,
        arguments,
        lock_path,
        route_selector=route_selector,
        observe_runtime=bool(arguments.observe_runtime),
    )
    if prepared_plan.plan is None:
        details = "; ".join(
            f"{status.route_id}: {status.reason}" for status in prepared_plan.statuses[:4]
        )
        raise BenchmarkError(
            "BENCH_LEARNING_NOT_ADMITTED",
            f"not admitted (see {prepared_plan.route_status_path.relative_to(root)}): {details}",
        )
    return plan_projection(prepared_plan.plan)


def _run(arguments: argparse.Namespace, root: Path, store: FileStore) -> JsonObject:
    lock_path = _resolve_lock_path(arguments.lock)
    prepared_task, prepared_plan = _prepare_task_and_plan(
        root,
        arguments,
        lock_path,
        route_selector=arguments.route,
        observe_runtime=True,
    )
    status = prepared_plan.statuses[0]
    if status.status != "admitted" or status.cell_id is None or prepared_plan.plan_path is None:
        raise BenchmarkError(
            "BENCH_LEARNING_NOT_ADMITTED",
            f"not admitted ({status.route_id}): {status.reason}",
        )
    return _execute_check(
        root,
        store,
        _ExecutionTarget(
            plan_path=prepared_plan.plan_path.relative_to(root),
            cell_id=status.cell_id,
            task_path=prepared_task.task_path.relative_to(root),
            run_id=arguments.run_id,
            lock_path=lock_path,
        ),
    )
