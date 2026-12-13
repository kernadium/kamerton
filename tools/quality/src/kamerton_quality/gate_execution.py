"""Parallel family execution of existing registered gates, with ordered result emission."""

from __future__ import annotations

import contextvars
import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock, Semaphore
from typing import TYPE_CHECKING

from kamerton_build import gpu_authority, gpu_slots

from . import (
    execution_cancellation,
    integrated_gpu_authority,
    machine_concurrency,
    resource_classification,
)
from .coverage_evidence import coverage_raw_reuse
from .registry_values import RegistryError, _print_gate_result, duplication_result_origin

if TYPE_CHECKING:
    from .development.development_runtime import RuntimeIdentity
    from .gate_registry import QualityComponent


def _recorded_success(row: Mapping[str, object]) -> bool:
    """A run that exited 0, or an approved test that reused its successful covered run."""
    if row.get("disposition") == "reused_successful_coverage":
        exit_code = row.get("coverage_observed_exit")
        return row.get("observed_exit") is None and type(exit_code) is int and exit_code == 0
    exit_code = row.get("observed_exit")
    return type(exit_code) is int and exit_code == 0


def component_baselines_from_log(
    root: Path,
    components: Sequence[QualityComponent],
    log: Path,
    log_sha256: str,
    identities: tuple[RuntimeIdentity | None, RuntimeIdentity | None],
) -> Mapping[str, str]:
    """Keep complete successful component results from an authenticated mixed-result log."""
    before, after = identities
    if (
        before is None
        or after != before
        or not before.observed()
        or log.is_symlink()
        or not log.is_file()
        or hashlib.sha256(log.read_bytes()).hexdigest() != log_sha256
    ):
        raise RegistryError("component result log or runtime is unbound")
    try:
        git = coverage_raw_reuse._source_git_host(root)
    except (OSError, ValueError) as error:
        raise RegistryError("component source Git host is absent") from error
    source, records = coverage_raw_reuse.reuse_source_identity(root, git)
    if records:
        raise RegistryError("component result source is not clean")
    observed: dict[str, list[Mapping[str, object]]] = {}
    for line in log.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and isinstance(row.get("component_id"), str):
            observed.setdefault(row["component_id"], []).append(row)
    kept: dict[str, str] = {}
    commit = source[1]
    for component in components:
        expected = {
            (gate, index): list(argv)
            for gate, commands in component.gates.items()
            for index, argv in enumerate(commands)
        }
        rows = observed.get(component.component_id, [])
        actual = {(row.get("gate_id"), row.get("command_index")): row for row in rows}
        if not expected or len(actual) != len(rows) or actual.keys() != expected.keys():
            continue
        if before.reusable(frozenset({component.component_id})) and all(
            actual[key].get("argv") == argv
            and _recorded_success(actual[key])
            and actual[key].get("status", "passed") == "passed"
            for key, argv in expected.items()
        ):
            kept[component.component_id] = commit
    return kept


@dataclass(frozen=True, slots=True)
class GateRow:
    component: QualityComponent
    gate: str
    index: int
    argv: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Outcome:
    observation: Mapping[str, object]
    error: Exception | None = None


def _failure(error: Exception) -> Mapping[str, object]:
    return {
        "observed_exit": None,
        "status": "failed",
        "error_type": type(error).__name__,
        "error": str(error),
    }


# Commands left out by --no-gpu or --gpu-only are skipped, not failed.
SKIPPED_NO_GPU = "skipped_no_gpu"
SKIPPED_GPU_ONLY = "skipped_gpu_only"
_SKIPPED_DISPOSITIONS = frozenset({SKIPPED_NO_GPU, SKIPPED_GPU_ONLY})
# A row not started (or stopped in flight) after an earlier failure triggered --fail-fast.
STOPPED_FAIL_FAST = "stopped_fail_fast"


def _stopped_outcome() -> _Outcome:
    return _Outcome({"status": "unavailable", "disposition": STOPPED_FAIL_FAST})


def _trigger_abort(
    abort: execution_cancellation.RunCancellation | None, dotnet_builds: _DotnetBuilds | None
) -> None:
    if abort is not None:
        abort.trigger()
    if dotnet_builds is not None:
        dotnet_builds.abort()


def _run_row(
    row: GateRow,
    execute: Callable[[GateRow], Mapping[str, object]],
    locks: Mapping[str, Lock | Semaphore],
    abort: execution_cancellation.RunCancellation | None = None,
    dotnet_builds: _DotnetBuilds | None = None,
) -> _Outcome:
    if abort is not None and abort.cancelled:
        return _stopped_outcome()
    resources = resource_classification.gate_resources(
        row.component.component_id, row.gate, row.argv
    )
    began: float | None = None
    try:
        with ExitStack() as stack:
            for name in sorted(resources, key=lambda item: (item == "gpu", item)):
                stack.enter_context(locks[name])
            if abort is not None and abort.cancelled:
                return _stopped_outcome()
            if abort is not None:
                stack.enter_context(execution_cancellation.using_cancellation(abort))
            began = time.monotonic()
            observation = execute(row)
            elapsed = {**observation, "elapsed_seconds": time.monotonic() - began}
            if (
                abort is not None
                and observation.get("disposition") != STOPPED_FAIL_FAST
                and not _successful(observation)
            ):
                _trigger_abort(abort, dotnet_builds)
            return _Outcome(elapsed)
    except gpu_authority.GpuWaitCancelledError:
        return _stopped_outcome()
    except Exception as error:
        if abort is not None:
            _trigger_abort(abort, dotnet_builds)
        observed = _failure(error)
        if began is not None:
            observed = {**observed, "elapsed_seconds": time.monotonic() - began}
        return _Outcome(observed, error)


def _build_path(row: GateRow) -> str:
    for selector in ("-B", "--build", "--test-dir"):
        if selector in row.argv:
            return row.argv[row.argv.index(selector) + 1]
    return row.component.path.as_posix()


def _consumes_built_output(row: GateRow) -> bool:
    return (
        "ctest" in row.argv
        or "--no-build" in row.argv
        or "--build" in row.argv
        or ("dotnet" in row.argv and "--no-restore" in row.argv)
    )


def _is_dotnet_build(row: GateRow) -> bool:
    return row.component.component_id.startswith("dotnet_") and row.gate == "build"


def _reads_dotnet_runners(row: GateRow) -> bool:
    return resource_classification.reads_built_dotnet_runners(row.component.component_id, row.gate)


class _DotnetBuilds:
    """Opens once every selected .NET build row has finished, whatever its result."""

    def __init__(self, pending: int) -> None:
        self._pending = pending
        self._lock = Lock()
        self.finished = Event()
        if pending == 0:
            self.finished.set()

    def finish_one(self) -> None:
        with self._lock:
            if self._pending > 0:
                self._pending -= 1
            if self._pending == 0:
                self.finished.set()

    def abort(self) -> None:
        with self._lock:
            self._pending = 0
            self.finished.set()


@dataclass(frozen=True, slots=True)
class _DuplicationCache:
    """Shared non-skipped duplication outcomes plus per-row skipped outcomes."""

    reused: Mapping[tuple[str, ...], _Outcome]
    skipped: Mapping[int, _Outcome]
    origins: Mapping[tuple[str, ...], tuple[GateRow, _Outcome]]

    def outcome_for(self, row: GateRow) -> _Outcome:
        return self.skipped.get(id(row)) or self.reused.get(tuple(row.argv), _stopped_outcome())

    def published(self, row: GateRow, outcome: _Outcome) -> _Outcome:
        if row.gate != "duplication":
            return outcome
        origin = self.origins.get(tuple(row.argv))
        if origin is not None and origin[0] is row:
            return origin[1]
        return outcome


@dataclass(frozen=True, slots=True)
class _RowDispatch:
    """Execution callbacks and duplication cache shared across family worker threads."""

    execute: Callable[[GateRow], Mapping[str, object]]
    locks: Mapping[str, Lock | Semaphore]
    duplication: _DuplicationCache
    skip_disposition: Callable[[GateRow], str | None] | None = None
    abort: execution_cancellation.RunCancellation | None = None


def _skipped_outcome(disposition: str) -> _Outcome:
    return _Outcome({"observed_exit": None, "disposition": disposition})


def _artifact_built(observation: Mapping[str, object]) -> bool:
    """Whether a build row actually produced or reused a passing build artifact."""
    return observation.get("observed_exit") == 0 or (
        observation.get("disposition") == "reused_successful_coverage"
        and observation.get("coverage_observed_exit") == 0
    )


def _evaluate_family_row(
    row: GateRow,
    dispatch: _RowDispatch,
    dotnet_builds: _DotnetBuilds,
    blockers: Sequence[str],
) -> _Outcome:
    skipped = None if dispatch.skip_disposition is None else dispatch.skip_disposition(row)
    if row.gate == "duplication":
        return dispatch.duplication.outcome_for(row)
    if skipped is not None:
        return _skipped_outcome(skipped)
    if blockers and _consumes_built_output(row):
        return _Outcome({"status": "unavailable", "blocked_by": list(blockers)})
    return _run_row(row, dispatch.execute, dispatch.locks, dispatch.abort, dotnet_builds)


def _run_family(
    rows: Sequence[GateRow],
    dispatch: _RowDispatch,
    dotnet_builds: _DotnetBuilds,
) -> tuple[_Outcome, ...]:
    results: list[_Outcome] = []
    unbuilt: dict[str, list[str]] = {}
    abort = dispatch.abort
    for row in rows:
        if abort is not None and abort.cancelled:
            results.append(_stopped_outcome())
            if _is_dotnet_build(row):
                dotnet_builds.finish_one()
            continue
        if _reads_dotnet_runners(row):
            dotnet_builds.finished.wait()
            if abort is not None and abort.cancelled:
                results.append(_stopped_outcome())
                continue
        build_path = _build_path(row)
        outcome = _evaluate_family_row(row, dispatch, dotnet_builds, unbuilt.get(build_path, ()))
        if row.gate == "build" and not _artifact_built(outcome.observation):
            unbuilt.setdefault(build_path, []).append(
                f"{row.component.component_id}:build:{row.index}"
            )
        results.append(outcome)
        if _is_dotnet_build(row):
            dotnet_builds.finish_one()
    return tuple(results)


def _successful(observation: Mapping[str, object]) -> bool:
    if (
        observation.get("observed_exit") == 0
        or observation.get("disposition") in _SKIPPED_DISPOSITIONS
    ):
        return True
    return (
        observation.get("disposition") == "reused_successful_coverage"
        and observation.get("coverage_observed_exit") == 0
    )


def _run_duplications(
    rows: Sequence[GateRow],
    execute: Callable[[GateRow], Mapping[str, object]],
    locks: Mapping[str, Lock | Semaphore],
    skip_disposition: Callable[[GateRow], str | None] | None = None,
    abort: execution_cancellation.RunCancellation | None = None,
) -> _DuplicationCache:
    """Run each distinct non-skipped duplication command once; skipped rows stay per-row."""
    reused: dict[tuple[str, ...], _Outcome] = {}
    skipped: dict[int, _Outcome] = {}
    origins: dict[tuple[str, ...], tuple[GateRow, _Outcome]] = {}
    for row in rows:
        if row.gate != "duplication":
            continue
        if abort is not None and abort.cancelled:
            break
        disposition = None if skip_disposition is None else skip_disposition(row)
        if disposition is not None:
            skipped[id(row)] = _skipped_outcome(disposition)
            continue
        key = tuple(row.argv)
        if key in reused:
            continue
        observed = _run_row(row, execute, locks, abort)
        if observed.observation.get("disposition") in _SKIPPED_DISPOSITIONS:
            skipped[id(row)] = observed
            continue
        origins[key] = row, observed
        observed_exit = observed.observation.get("observed_exit")
        reused[key] = _Outcome(
            duplication_result_origin(row.component.component_id, row.index, observed_exit)
            if isinstance(observed_exit, int)
            else observed.observation,
            observed.error,
        )
        if abort is not None and abort.cancelled:
            break
    return _DuplicationCache(reused, skipped, origins)


def _publish(
    row: GateRow,
    observation: Mapping[str, object],
    observer: Callable[[GateRow, Mapping[str, object]], None] | None,
) -> None:
    if observer is not None:
        observer(row, observation)
    public = {name: value for name, value in observation.items() if name != "elapsed_seconds"}
    _print_gate_result(row.argv, row.component.component_id, row.gate, row.index, public)


def run_families(
    components: Sequence[QualityComponent],
    execute: Callable[[GateRow], Mapping[str, object]],
    *,
    observe: Callable[[GateRow, Mapping[str, object]], None] | None = None,
    skip_disposition: Callable[[GateRow], str | None] | None = None,
    fail_fast: bool | execution_cancellation.RunCancellation = False,
) -> bool:
    # Read the side-by-side and memory settings first, so invalid values refuse before launch.
    workers = resource_classification.worker_count()
    plan = integrated_gpu_authority.active_plan()
    gpu_lock = None if plan is None else plan.authority.lock_path
    gpu_limit = (
        getattr(plan.authority, "max_slots", 1)
        if plan is not None
        else (gpu_slots.active_max_slots() or 1)
    )
    abort = (
        fail_fast
        if isinstance(fail_fast, execution_cancellation.RunCancellation)
        else (execution_cancellation.RunCancellation() if fail_fast else None)
    )
    families: dict[str, list[GateRow]] = {}
    rows: list[GateRow] = []
    for component in components:
        for gate in sorted(component.gates):
            for index, argv in enumerate(component.gates[gate]):
                row = GateRow(component, gate, index, argv)
                rows.append(row)
                families.setdefault(component.path.as_posix(), []).append(row)
    # Serialize only genuine shared-output writers/readers (rust-target, dotnet-output, coverage).
    locks: dict[str, Lock | Semaphore] = {
        **{name: Lock() for name in ("rust-target", "dotnet-output", "coverage-evidence")},
        "gpu": Semaphore(gpu_limit),
    }
    duplication = _run_duplications(rows, execute, locks, skip_disposition, abort)
    dotnet_builds = _DotnetBuilds(sum(1 for row in rows if _is_dotnet_build(row)))
    # A family that reads the built runners is submitted last, so it never holds a worker that
    # a build it waits for still needs.
    order = sorted(families, key=lambda family: any(map(_reads_dotnet_runners, families[family])))
    if abort is not None and abort.cancelled:
        results = {id(row): _stopped_outcome() for row in rows}
    else:
        dispatch = _RowDispatch(execute, locks, duplication, skip_disposition, abort)
        with (
            machine_concurrency.using_lane_controls(workers, gpu_lock=gpu_lock),
            ThreadPoolExecutor(max_workers=workers) as pool,
        ):
            futures = {
                family: pool.submit(
                    contextvars.copy_context().run,
                    _run_family,
                    families[family],
                    dispatch,
                    dotnet_builds,
                )
                for family in order
            }
            results = {
                id(row): result
                for family, family_rows in families.items()
                for row, result in zip(family_rows, futures[family].result(), strict=True)
            }
    passed = True
    errors: list[Exception] = []
    for row in rows:
        outcome = duplication.published(row, results[id(row)])
        observation = outcome.observation
        if outcome.error is not None:
            errors.append(outcome.error)
        _publish(row, observation, observe)
        passed = _successful(observation) and passed
    if errors:
        raise errors[0]
    return passed
