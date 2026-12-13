"""Concurrent child launches; one coordinator owns coverage state and ordered bindings."""

from __future__ import annotations

import contextvars
import hashlib
import importlib
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

from kamerton_build import gpu_authority

from .. import (
    execution_cancellation,
    execution_resources,
    integrated_gpu_authority,
    machine_concurrency,
    resource_classification,
)
from ..coverage_evidence.coverage_raw_reuse import CoveragePart, validate_part
from . import coverage_execution_dependencies, coverage_execution_timings

if TYPE_CHECKING:
    from .coverage_execution_commands import _RunState

Command = Mapping[str, object]
LaunchResult = tuple[tuple[str, ...], int]
capturing_command_timings = coverage_execution_timings.capturing_command_timings


@dataclass(frozen=True, slots=True)
class Callbacks:
    prepare: Callable[[_RunState, Command, bool], None]
    launch: Callable[[_RunState, Command], LaunchResult]
    finish: Callable[[_RunState, Command, int, bool], None]
    bind: Callable[[_RunState, Command], None]


class _StoppedInFlightError(Exception):
    def __init__(
        self, argv: tuple[str, ...], observed_exit: int, elapsed_seconds: float | None = None
    ) -> None:
        super().__init__("coverage command stopped in flight (--fail-fast)")
        self.argv = argv
        self.observed_exit = observed_exit
        self.elapsed_seconds = elapsed_seconds


def _launch_with_cancellation(
    cancel: execution_cancellation.RunCancellation | None,
    launch: Callable[[_RunState, Command], LaunchResult],
    state: _RunState,
    command: Command,
) -> LaunchResult:
    try:
        if cancel is None:
            return launch(state, command)
        with execution_cancellation.using_cancellation(cancel):
            argv, observed_exit = launch(state, command)
            if cancel.last_stopped_in_flight:
                raise _StoppedInFlightError(argv, observed_exit)
            return argv, observed_exit
    except gpu_authority.GpuWaitCancelledError as error:
        raise execution_cancellation.CommandCancelledError(str(error)) from error


@dataclass(slots=True)
class _Collection:
    state: _RunState
    commands: Sequence[Command]
    prepare: Callable[[_RunState, Command, bool], None]
    launch: Callable[[_RunState, Command], LaunchResult]
    finish: Callable[[_RunState, Command, int, bool], None]
    bind: Callable[[_RunState, Command], None]
    rows: dict[int, Command] = field(default_factory=dict)
    errors: dict[int, Exception] = field(default_factory=dict)
    failed: set[str] = field(default_factory=set)
    completed: set[str] = field(default_factory=set)
    running: dict[Future[LaunchResult], int] = field(default_factory=dict)
    timings: dict[int, float] = field(default_factory=dict)
    busy: set[str] = field(default_factory=set)
    busy_gpu: int = 0
    max_gpu_slots: int = 1
    cursor: int = 0
    bind_after_failure: bool = False
    fail_fast: bool = False
    cancel: execution_cancellation.RunCancellation | None = None

    def identifier(self, index: int) -> str:
        return cast(str, self.commands[index]["id"])

    def observe(self, index: int, observation: Command) -> None:
        self.rows[index] = observation
        self.state.observations[:] = [self.rows[position] for position in sorted(self.rows)]

    def reject(self, index: int, error: Exception) -> None:
        command = self.commands[index]
        self.observe(
            index,
            {
                "id": command["id"],
                "argv": command["argv"],
                "observed_exit": None,
                **self.rows.get(index, {}),
                "status": "failed",
                "error": str(error),
                "error_type": type(error).__name__,
            },
        )
        self.failed.add(self.identifier(index))
        self.completed.add(self.identifier(index))
        self.errors[index] = error
        if self.fail_fast and self.cancel is not None:
            self.cancel.trigger()
        print(f"coverage command failed: {self.identifier(index)}: {error}", file=sys.stderr)

    def stopped(self, index: int) -> None:
        command = self.commands[index]
        self.observe(
            index,
            {
                "id": command["id"],
                "argv": command["argv"],
                "status": "unavailable",
                "disposition": "stopped_fail_fast",
            },
        )
        self.completed.add(self.identifier(index))
        print(f"coverage command stopped (--fail-fast): {self.identifier(index)}", file=sys.stderr)

    def unavailable(self, index: int, blockers: Sequence[str]) -> None:
        command = self.commands[index]
        self.observe(
            index,
            {
                "id": command["id"],
                "argv": command["argv"],
                "status": "unavailable",
                "blocked_by": list(blockers),
            },
        )
        self.failed.add(self.identifier(index))
        self.completed.add(self.identifier(index))
        print(
            f"coverage command unavailable: {self.identifier(index)}: {blockers}", file=sys.stderr
        )

    def _observe_row(
        self, index: int, command: Command, argv: tuple[str, ...], observed_exit: int
    ) -> None:
        command_id = str(command["id"])
        extra = (
            {"python_coverage_core": self.state.python_core_observations[command_id]}
            if command_id in self.state.python_core_observations
            else {}
        )
        self.observe(
            index,
            {"id": command["id"], "argv": list(argv), "observed_exit": observed_exit, **extra},
        )

    def _run_timed(self, command: Command, index: int) -> LaunchResult:
        result, elapsed = coverage_execution_timings.measure_launch(
            lambda: _launch_with_cancellation(self.cancel, self.launch, self.state, command),
            passthrough=(execution_cancellation.CommandCancelledError,),
            on_stopped=lambda err, dt: (
                _StoppedInFlightError(err.argv, err.observed_exit, dt)
                if isinstance(err, _StoppedInFlightError)
                else err
            ),
        )
        self.timings[index] = elapsed
        return result

    def complete(self, future: Future[LaunchResult], index: int) -> None:
        command = self.commands[index]
        command_id = str(command["id"])
        resources = resource_classification.coverage_resources(command)
        self.busy.difference_update(resources - {"gpu"})
        if "gpu" in resources:
            self.busy_gpu = max(0, self.busy_gpu - 1)
        record_timing = coverage_execution_timings.record_command_timing
        elapsed = self.timings.pop(index, None)
        try:
            argv, observed_exit = future.result()
            if elapsed is not None:
                record_timing(self.state, command_id, elapsed)
            self._observe_row(index, command, argv, observed_exit)
            self.finish(self.state, command, observed_exit, index == len(self.commands) - 1)
            self.completed.add(self.identifier(index))
        except execution_cancellation.CommandCancelledError:
            self.stopped(index)
        except _StoppedInFlightError as stopped:
            record_timing(self.state, command_id, stopped.elapsed_seconds)
            self.observe(
                index,
                {
                    "id": command["id"],
                    "argv": list(stopped.argv),
                    "observed_exit": stopped.observed_exit,
                    "status": "unavailable",
                    "disposition": "stopped_fail_fast",
                },
            )
            self.completed.add(self.identifier(index))
            print(f"coverage command stopped (--fail-fast): {command_id}", file=sys.stderr)
        except coverage_execution_timings.TimedFailureError as failure:
            record_timing(self.state, command_id, failure.elapsed_seconds)
            self.reject(index, failure.original)
        except Exception as error:
            self.reject(index, error)

    def drain_bindings(self) -> None:
        # Preserve the authenticated raw-binding chain even when later families finish first.
        # Independent failed-round raw remains unbound and enters the existing quarantine.
        while self.cursor in self.rows:
            index = self.cursor
            row = self.rows[index]
            stopped = row.get("disposition") == "stopped_fail_fast"
            if (
                (not self.failed or self.bind_after_failure)
                and not stopped
                and self.identifier(index) not in self.failed
            ):
                try:
                    self.bind(self.state, self.commands[index])
                except Exception as error:
                    self.reject(index, error)
            self.cursor += 1

    def submit(
        self, pool: ThreadPoolExecutor, index: int, dependencies: Mapping[str, frozenset[str]]
    ) -> bool:
        required = dependencies[self.identifier(index)]
        if not required <= self.completed:
            return False
        blockers = sorted(required & self.failed)
        if blockers:
            self.unavailable(index, blockers)
            return True
        command = self.commands[index]
        resources = resource_classification.coverage_resources(command)
        exclusive_resources = resources - {"gpu"}
        if (exclusive_resources & self.busy) or (
            "gpu" in resources and self.busy_gpu >= self.max_gpu_slots
        ):
            return False
        try:
            self.prepare(self.state, command, index == len(self.commands) - 1)
        except Exception as error:
            self.reject(index, error)
            return True
        self.busy.update(exclusive_resources)
        if "gpu" in resources:
            self.busy_gpu += 1
        self.running[
            pool.submit(
                contextvars.copy_context().run,
                self._run_timed,
                command,
                index,
            )
        ] = index
        return True


def _collect(collection: _Collection) -> None:
    dependencies = coverage_execution_dependencies.command_dependencies(
        collection.commands, dotnet_active=collection.state.dotnet_active
    )
    pending = set(range(len(collection.commands)))
    workers = resource_classification.worker_count()
    plan = integrated_gpu_authority.active_plan()
    gpu_lock = None if plan is None else plan.authority.lock_path
    collection.max_gpu_slots = 1 if plan is None else getattr(plan.authority, "max_slots", 1)
    with (
        machine_concurrency.using_lane_controls(workers, gpu_lock=gpu_lock),
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        while pending or collection.running:
            collection.drain_bindings()
            if collection.fail_fast and collection.failed:
                for index in sorted(pending):
                    collection.stopped(index)
                pending.clear()
            prior_pending = len(pending)
            for index in sorted(pending):
                if len(collection.running) == workers or (
                    collection.fail_fast and collection.failed
                ):
                    break
                if collection.submit(pool, index, dependencies):
                    pending.remove(index)
                    collection.drain_bindings()
            if collection.running:
                done, _unfinished = wait(collection.running, return_when=FIRST_COMPLETED)
                for future in sorted(done, key=collection.running.__getitem__):
                    collection.complete(future, collection.running.pop(future))
                collection.drain_bindings()
            elif pending and len(pending) == prior_pending:
                raise RuntimeError("coverage command dependencies have no runnable producer")


def collect_independent_commands(
    state: _RunState,
    commands: Sequence[Command],
    *,
    callbacks: Callbacks,
    bind_after_failure: bool = False,
    log_directory: Path | None = None,
) -> tuple[Exception, ...]:
    """Run commands side by side; each keeps its own output log while the collection runs."""
    fail_fast = state.fail_fast
    collection = _Collection(
        state,
        commands,
        callbacks.prepare,
        callbacks.launch,
        callbacks.finish,
        callbacks.bind,
        bind_after_failure=bind_after_failure,
        fail_fast=fail_fast,
        cancel=execution_cancellation.RunCancellation() if fail_fast else None,
    )
    state.log_directory = log_directory or execution_resources.fresh_log_directory(
        state.root, "collection"
    )
    print(f"per-command logs: {state.log_directory}", file=sys.stderr)
    try:
        _collect(collection)
    finally:
        state.log_directory = None
    return tuple(collection.errors[index] for index in sorted(collection.errors))


def select_part_commands(
    commands: Sequence[Command],
    requested: frozenset[str],
    carried: Sequence[tuple[CoveragePart, Mapping[str, str]]],
    *,
    dotnet_active: bool,
    root: Path,
) -> tuple[Command, ...]:
    """Close requested registered commands over dependencies not already proven by valid parts."""
    registered = {cast(str, command["id"]): command for command in commands}
    if len(registered) != len(commands) or not requested <= registered.keys():
        raise ValueError("coverage command selection is not registered")
    completed: set[str] = set()
    for part, inputs in carried:
        validate_part(part, inputs, root=root)
        for observation in part.commands:
            identifier = observation.get("id")
            if not isinstance(identifier, str) or identifier not in registered:
                raise ValueError("carried coverage command is not registered")
            if observation.get("argv") != registered[identifier].get("argv"):
                raise ValueError("carried coverage command arguments differ")
            completed.add(identifier)
    if dotnet_active and not any(part.part_id == "integrity" for part, _ in carried):
        completed.difference_update({"dotnet_restore_locked", "dotnet_build_release"})
    dependencies = coverage_execution_dependencies.command_dependencies(
        commands, dotnet_active=dotnet_active
    )
    selected = set(requested)
    pending = list(requested)
    while pending:
        identifier = pending.pop()
        for dependency in dependencies[identifier] - completed - selected:
            selected.add(dependency)
            pending.append(dependency)
    return tuple(command for command in commands if command["id"] in selected)


def collect_selected_parts(
    state: _RunState,
    commands: Sequence[Command],
    requested: frozenset[str],
    carried: Sequence[tuple[CoveragePart, Mapping[str, str]]],
    *,
    callbacks: Callbacks,
) -> tuple[Exception, ...]:
    """Use the same executor/resources for a dependency-closed selection; never bless a full run."""
    selected = select_part_commands(
        commands, requested, carried, dotnet_active=state.dotnet_active, root=state.root
    )
    if any(command["id"] == "coverage_verify" for command in selected):
        raise ValueError("selected parts use the projection join, not fresh-full verification")
    selected_callbacks = Callbacks(
        lambda current, command, _final: callbacks.prepare(current, command, False),
        callbacks.launch,
        lambda current, command, observed_exit, _final: callbacks.finish(
            current, command, observed_exit, False
        ),
        callbacks.bind,
    )
    return collect_independent_commands(
        state, selected, callbacks=selected_callbacks, bind_after_failure=True
    )


def _raw_paths() -> Mapping[str, str]:
    raw = importlib.import_module("kamerton_quality.coverage_evidence.coverage_raw_bindings")
    return {
        "rust_llvm_cov_json": raw.RUST_RAW_PATH,
        "python_coverage_json": raw.PYTHON_RAW_PATH,
        raw.PYTHON_CANONICAL_SUITE_COMMAND_ID: raw.PYTHON_CANONICAL_SUITE_RAW_PATH,
        "dotnet_coverlet_tensorpack_json": raw.DOTNET_RAW_PATH,
        raw.CPP_COLLECTION_COMMAND_ID: raw.CPP_RAW_PATH,
        raw.JULIA_COLLECTION_COMMAND_ID: raw.JULIA_RAW_PATH,
        raw.JULIA_BRIDGE_COLLECTION_COMMAND_ID: raw.JULIA_BRIDGE_RAW_PATH,
    }


def bind_selected_raw(root: Path, command: object, bindings: dict[str, str]) -> None:
    """Authenticate the selected raw chain without requiring unrelated canonical raw files."""
    error = importlib.import_module(
        "kamerton_quality.coverage_evidence.coverage_raw_bindings"
    ).CoverageArtifactError
    for relative, digest in bindings.items():
        path = root / relative
        if (
            path.is_symlink()
            or not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise error("selected raw output changed after collection")
    fresh_relative = _raw_paths().get(str(command))
    if fresh_relative is not None:
        path = root / fresh_relative
        if path.is_symlink() or not path.is_file():
            raise error("selected raw output is absent")
        bindings[fresh_relative] = hashlib.sha256(path.read_bytes()).hexdigest()


def _part_callbacks(bindings: dict[str, str]) -> Callbacks:
    execution = importlib.import_module("kamerton_quality.coverage_execution.coverage_execution")

    def prepare(state: _RunState, command: Command, _final: bool) -> None:
        if command["id"] != "python_coverage_erase":
            execution._before_command(state, command, final=False)
        execution._mark_fresh_collection(state, command["id"])

    return Callbacks(
        prepare,
        execution._launch_command,
        lambda state, command, observed_exit, _final: execution._finish_command(
            state, command, observed_exit, False
        ),
        lambda state, command: bind_selected_raw(state.root, command["id"], bindings),
    )


def run_selected_parts(
    root: Path,
    requested: frozenset[str],
    carried: Sequence[tuple[CoveragePart, Mapping[str, str]]],
    output: Path,
) -> tuple[Exception, ...]:
    """Run registered selected units with genuine observations and independent raw custody."""
    execution = importlib.import_module("kamerton_quality.coverage_execution.coverage_execution")
    replay = importlib.import_module("kamerton_quality.coverage_evidence.coverage_part_replay")
    runtime = importlib.import_module("kamerton_quality.development.development_runtime")
    registry = importlib.import_module("kamerton_quality.gate_registry")
    reuse = importlib.import_module("kamerton_quality.coverage_evidence.coverage_raw_reuse")
    error = importlib.import_module(
        "kamerton_quality.coverage_evidence.coverage_raw_bindings"
    ).CoverageArtifactError
    if output.exists() or output.is_symlink() or not output.is_relative_to(root / "build"):
        raise error("part execution output is not a fresh build path")
    components = registry.validate_quality_registry(root / "spec/quality-gates.json", root)
    before = runtime.observe_runtime(root, components)
    if before is None:
        raise error("part execution runtime is unavailable")
    proven = tuple((part, replay.part_inputs(part, root, identity=before)) for part, _ in carried)
    replay.require_part_policy(root)
    source = reuse.source_environment(root, os.environ)
    document: dict[str, object] = {
        "schema": "kamerton.coverage-part-execution/v1",
        "source_commit": source["KAMERTON_SOURCE_COMMIT"],
        "source_tree": source["KAMERTON_SOURCE_TREE"],
        "before": asdict(before),
        "after": None,
        "commands": [],
    }
    execution.write_canonical_json(output, document)
    with execution.coverage_outer.outer_run_lock(root):
        state, commands = execution._prepare_run(root)
        selected = select_part_commands(
            commands, requested, proven, dotnet_active=state.dotnet_active, root=root
        )
        for command in selected:
            relative = _raw_paths().get(str(command["id"]))
            if relative and ((root / relative).exists() or (root / relative).is_symlink()):
                raise error("prior raw evidence requires lossless disposition")
        if any(str(command["id"]).startswith("dotnet_") for command in selected):
            execution.coverage_failure.recover_round(root)
            execution._initialize_dotnet_round(state, commands)
        bindings: dict[str, str] = {}
        errors = collect_selected_parts(
            state, commands, requested, proven, callbacks=_part_callbacks(bindings)
        )
        after = runtime.observe_runtime(root, components)
        document.update(
            commands=state.observations,
            after=asdict(after) if after else None,
            raw_bindings=bindings,
        )
        execution.write_canonical_json(output, document)
        bind_selected_raw(root, None, bindings)
        if after != before or reuse.source_environment(root, os.environ) != source:
            raise error("source or runtime changed during selected execution")
        if errors:
            execution.coverage_rust_lifecycle.quarantine_after_failure(state, errors[0])
        # A selected .NET build is not a full single-round run. Preserve its real journal and
        # receipts until the selected evidence is retained; the existing recovery owns disposal.
        return errors
