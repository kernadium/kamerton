"""Capture current executor outcomes and retain their existing typed part evidence."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from .. import fail_fast as _fail_fast
from .. import gate_registry
from ..coverage_core import coverage_gate
from ..coverage_dotnet import coverage_dotnet_build
from ..coverage_evidence import coverage_observations, coverage_raw_reuse
from ..coverage_evidence.coverage_scope import FULL_COVERAGE_SCOPE, CoverageScope
from ..coverage_execution import (
    coverage_execution,
    coverage_execution_commands,
    coverage_execution_dependencies,
    coverage_execution_parallel,
)
from ..coverage_rust import coverage_rust_environment
from ..development import development_runtime
from ..gate_execution import GateRow
from .model import Language
from .state import ordinary_components


def copy_record(source: Path, destination: Path) -> Path:
    """Copy owned regular evidence once; no aliases, overwrite or unbounded read buffer."""
    if (
        source.is_symlink()
        or not source.is_file()
        or destination.exists()
        or destination.is_symlink()
    ):
        raise ValueError("language evidence source or fresh destination is unsafe")
    destination.parent.mkdir(parents=True, exist_ok=True)
    before = source.stat()
    with source.open("rb") as reader, destination.open("xb") as writer:
        shutil.copyfileobj(reader, writer, length=65536)
    after = source.stat()
    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    if (
        any(getattr(before, field) != getattr(after, field) for field in fields)
        or hashlib.sha256(source.read_bytes()).digest()
        != hashlib.sha256(destination.read_bytes()).digest()
    ):
        raise ValueError("language evidence changed during retention")
    return destination


def move_record(source: Path, destination: Path) -> Path:
    if (
        source.is_symlink()
        or not source.is_file()
        or destination.exists()
        or destination.is_symlink()
    ):
        raise ValueError("owned language output or fresh destination is unsafe")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.stat().st_dev != destination.parent.stat().st_dev:
        raise ValueError("owned language output retention crosses filesystems")
    source.rename(destination)
    return destination


def run_ordinary(
    root: Path,
    language: Language,
    comparison: str,
    output: Path,
    covered: gate_registry.CoveredTests | None = None,
) -> tuple[bool, str | None]:
    components = ordinary_components(language.components, root=root)
    with output.open("x", encoding="utf-8") as stream:

        def observe(row: GateRow, observation: Mapping[str, object]) -> None:
            document = {
                "component_id": row.component.component_id,
                "gate_id": row.gate,
                "command_index": row.index,
                "argv": list(row.argv),
                "expected_exit": 0,
                **observation,
            }
            stream.write(json.dumps(document, sort_keys=True) + "\n")
            stream.flush()

        try:
            cargo = coverage_rust_environment.registered_gate_inputs(root, components, os.environ)
            # Side-by-side commands share the forwarded streams; each also keeps its own log.
            # A stand-alone pass needs a fresh folder. After the language's covered run (its
            # proof is `covered`), the pass logs into the folder that run already created.
            logs = output.parent / "command-logs"
            logs.mkdir(exist_ok=covered is not None)
            recording = gate_registry.GateRecording(
                logs, observe, covered, fail_fast=_fail_fast.is_active()
            )
            passed = gate_registry.run_registered_gates(
                root, components, cargo, comparison, recording=recording
            )
            return passed, None
        except Exception as error:
            # Setup errors raise before any row starts; a row's error is raised only after the
            # family executor has drained every independent row.
            return False, f"{type(error).__name__}: {error}"


def _shared_build_record(inputs: PartRunInputs, source: Path) -> Path:
    destination = inputs.attempt / "build-records" / source.relative_to(inputs.state.root)
    if destination.exists():
        if (
            destination.is_symlink()
            or hashlib.sha256(destination.read_bytes()).digest()
            != hashlib.sha256(source.read_bytes()).digest()
        ):
            raise ValueError("current shared build evidence differs")
        return destination
    return copy_record(source, destination)


def _records(
    inputs: PartRunInputs,
    directory: Path,
    part_id: str,
    commands: Sequence[Mapping[str, object]],
    execution: Path,
) -> Mapping[str, Path]:
    root = inputs.state.root
    raw_paths = coverage_execution_parallel._raw_paths()
    records: dict[str, Path] = {"before": execution, "after": execution, "observations": execution}
    for command in commands:
        identifier = str(command["id"])
        relative = raw_paths.get(identifier)
        if relative is None:
            continue
        role = (
            "bridge_raw"
            if "bridge" in relative
            else "canonical_raw"
            if "canonical-suite" in relative
            else "raw"
        )
        retain = copy_record if part_id == "dotnet" else move_record
        records[role] = retain(root / relative, directory / (role + Path(relative).suffix))
    records["census"] = copy_record(root / "build/coverage/census.json", directory / "census.json")
    if part_id in {"integrity", "dotnet"}:
        records["build"] = _shared_build_record(
            inputs, root / coverage_dotnet_build.BUILD_RECEIPT_PATH
        )
        for path in coverage_dotnet_build.consumed_paths(root):
            relative = path.relative_to(root).as_posix()
            records["dotnet_artifact:" + relative] = _shared_build_record(inputs, path)
    if part_id == "integrity":
        records["check"] = copy_record(
            root / "build/quality/check-tests.json", directory / "check.json"
        )
        records["mutation"] = copy_record(
            root / "build/quality/mutate-checkers.json", directory / "mutation.json"
        )
    log = directory / "commands.jsonl"
    with log.open("x", encoding="utf-8") as stream:
        for command in commands:
            stream.write(json.dumps(command, sort_keys=True) + "\n")
    records["log"] = log
    return records


@dataclass(frozen=True, slots=True)
class PartRunInputs:
    state: coverage_execution._RunState
    runtime: development_runtime.RuntimeIdentity
    source: Mapping[str, str]
    prefix: tuple[Mapping[str, object], ...]
    attempt: Path


_PYTHON_COVERAGE_LOCK: ContextVar[threading.Lock | None] = ContextVar(
    "kamerton_python_coverage_lock", default=None
)


@contextmanager
def using_python_coverage_lock(lock: threading.Lock | None) -> Iterator[None]:
    """Serialize concurrent python and tooling coverage parts sharing build/coverage/python."""
    token = _PYTHON_COVERAGE_LOCK.set(lock)
    try:
        yield
    finally:
        _PYTHON_COVERAGE_LOCK.reset(token)


def _isolated_run_state(
    state: coverage_execution._RunState, *, fail_fast: bool
) -> coverage_execution._RunState:
    raw: object = state
    if not isinstance(raw, coverage_execution_commands._RunState):
        return state
    return replace(
        raw,
        build_commands=list(raw.build_commands),
        build_exits=list(raw.build_exits),
        observations=[],
        command_timings={},
        python_core_observations={},
        failure_exits=dict(raw.failure_exits),
        julia_precompiled_routes=set(raw.julia_precompiled_routes),
        log_directory=None,
        fail_fast=raw.fail_fast or fail_fast,
    )


def _execution_record(
    inputs: PartRunInputs,
    directory: Path,
    observed: Sequence[Mapping[str, object]],
    bindings: Mapping[str, str],
    timings: Mapping[str, float] | None = None,
) -> Path:
    root = inputs.state.root
    components = gate_registry.validate_quality_registry(root / "spec/quality-gates.json", root)
    after = development_runtime.observe_runtime(root, components)
    document = {
        "schema": "kamerton.coverage-part-execution/v1",
        "source_commit": inputs.source["KAMERTON_SOURCE_COMMIT"],
        "source_tree": inputs.source["KAMERTON_SOURCE_TREE"],
        "before": asdict(inputs.runtime),
        "after": asdict(after) if after else None,
        "commands": list(observed),
        "raw_bindings": dict(bindings),
        **({"command_timings": dict(timings)} if timings else {}),
    }
    path = directory / "execution.json"
    coverage_gate.write_canonical_json(path, document)
    if (
        after != inputs.runtime
        or coverage_raw_reuse.source_environment(root, os.environ) != inputs.source
    ):
        raise ValueError("source or runtime changed during language execution")
    return path


def _move_python_coverage_data(state: coverage_execution._RunState, directory: Path) -> None:
    data = state.root / state.environment["COVERAGE_FILE"]
    shards_dir = directory / "collector-data-shards"
    for path in coverage_execution_commands.python_coverage_data_paths(
        state.root, state.environment["COVERAGE_FILE"]
    ):
        if path == data:
            move_record(path, directory / "collector-data")
        else:
            shards_dir.mkdir(exist_ok=True)
            move_record(path, shards_dir / path.name)


def _retain_partial(
    state: coverage_execution._RunState,
    part_id: str,
    directory: Path,
    commands: Sequence[Mapping[str, object]],
) -> None:
    if part_id in {"python", "tooling"}:
        _move_python_coverage_data(state, directory)
    for command in commands:
        relative = coverage_execution_parallel._raw_paths().get(str(command["id"]))
        if relative is not None and (state.root / relative).exists():
            move_record(state.root / relative, directory / ("partial-" + Path(relative).name))


def _execute_part_commands(
    inputs: PartRunInputs,
    part_id: str,
    directory: Path,
    commands: Sequence[Mapping[str, object]],
    *,
    fail_fast: bool,
) -> tuple[tuple[Mapping[str, object], ...], Path, tuple[str, ...]]:
    shared_state = inputs.state
    root = shared_state.root
    for command in commands:
        relative = coverage_execution_parallel._raw_paths().get(str(command["id"]))
        if relative is not None and ((root / relative).exists() or (root / relative).is_symlink()):
            raise ValueError("prior raw evidence requires lossless disposition")
    command_ids = {command["id"] for command in commands}
    carried_prefix = tuple(row for row in inputs.prefix if row["id"] in command_ids)
    carried_ids = {command["id"] for command in carried_prefix}
    selected = tuple(row for row in commands if row["id"] not in carried_ids)
    state = _isolated_run_state(shared_state, fail_fast=fail_fast)
    if state is shared_state:
        state.observations.clear()
    bindings: dict[str, str] = {}
    logs = directory.parent / "command-logs"  # shared with the language's ordinary commands
    logs.mkdir(exist_ok=True)
    previous_fail_fast = state.fail_fast
    if fail_fast:
        state.fail_fast = True
    try:
        errors = (
            coverage_execution_parallel.collect_independent_commands(
                state,
                selected,
                callbacks=coverage_execution_parallel._part_callbacks(bindings),
                bind_after_failure=True,
                log_directory=logs,
            )
            if selected
            else ()
        )
    finally:
        if state is shared_state:
            state.fail_fast = previous_fail_fast
        elif part_id == "dotnet":
            shared_state.failure_exits.update(state.failure_exits)
    observed = (*carried_prefix, *state.observations)
    timings = dict(getattr(state, "command_timings", {}))
    execution = _execution_record(inputs, directory, observed, bindings, timings)
    messages = tuple(f"{type(error).__name__}: {error}" for error in errors)
    if errors:
        _retain_partial(state, part_id, directory, selected)
    elif part_id in {"python", "tooling"}:
        _move_python_coverage_data(state, directory)
    return observed, execution, messages


def run_part(
    inputs: PartRunInputs,
    part_id: str,
    directory: Path,
    *,
    fail_fast: bool = False,
    scope: CoverageScope = FULL_COVERAGE_SCOPE,
) -> tuple[coverage_raw_reuse.CoveragePart | None, tuple[str, ...]]:
    """The current registered unit uses the existing dispatcher, dependencies and raw binder."""
    root = inputs.state.root
    if (
        not directory.is_relative_to(root / "build")
        or directory.parent.resolve() != directory.parent
    ):
        raise ValueError("language evidence directory escapes its current build root")
    directory.mkdir()
    commands = coverage_execution_dependencies.registered_part_commands(root, part_id, scope=scope)
    python_lock = _PYTHON_COVERAGE_LOCK.get() if part_id in {"python", "tooling"} else None
    with python_lock if python_lock is not None else nullcontext():
        observed, execution, messages = _execute_part_commands(
            inputs, part_id, directory, commands, fail_fast=fail_fast
        )
        if messages:
            return None, messages
    try:
        records = _records(inputs, directory, part_id, observed, execution)
        captured = coverage_raw_reuse.PartCapture(
            {}, tuple(observed), tuple(records.values()), {}, records
        )
        part = coverage_raw_reuse.record_part(
            root, part_id, inputs.attempt.name, captured, scope=scope
        )
    except (OSError, ValueError) as error:
        return None, (f"{type(error).__name__}: {error}",)
    return part, ()


def approved_tests(
    root: Path,
    language: Language,
    *,
    scope: CoverageScope = FULL_COVERAGE_SCOPE,
) -> Mapping[tuple[str, int], str]:
    """This language's approved duplicate test rows, which run once, under coverage.

    Without a readable approved list nothing is reused, so every test runs in both passes.
    """
    try:
        approved = gate_registry.approved_duplicate_tests(root)
    except OSError, gate_registry.RegistryError:
        return {}
    allowed = scope.filter_components(language.language_id, language.component_ids)
    return {row: command for row, command in approved.items() if row[0] in allowed}


def reuse_context(inputs: PartRunInputs) -> Mapping[str, object] | Exception:
    """The five-field reuse context before the covered run, or why it cannot be bound."""
    try:
        return coverage_observations.current_reuse_context(
            inputs.state.root, child_environment=inputs.state.environment
        )
    except Exception as error:  # reported when reuse is attempted; the tests then run
        return error


def _has_passing_command(commands: Sequence[object]) -> bool:
    return any(
        isinstance(row, dict)
        and type(row.get("observed_exit")) is int
        and row.get("observed_exit") == 0
        for row in commands
    )


def _execution_proof(
    inputs: PartRunInputs,
    part: coverage_raw_reuse.CoveragePart | None,
    collector: Path,
) -> Mapping[str, object] | None:
    execution = collector / "execution.json"
    if inputs.state.bound is None or not execution.is_file():
        return None
    document = json.loads(execution.read_bytes())
    commands = document.get("commands") if isinstance(document, dict) else None
    if (
        not isinstance(document, dict)
        or not isinstance(commands, list)
        or ("after" in document and document.get("after") != document.get("before"))
        or (
            inputs.source
            and any(
                key in document and document.get(key) != inputs.source.get(env_key)
                for key, env_key in (
                    ("source_commit", "KAMERTON_SOURCE_COMMIT"),
                    ("source_tree", "KAMERTON_SOURCE_TREE"),
                )
            )
        )
        or (part is None and not _has_passing_command(commands))
    ):
        return None
    return {
        "commands": commands,
        "coverage_input_sha256": coverage_execution._bound_input(inputs.state.bound)[0],
    }


def covered_tests(
    inputs: PartRunInputs,
    approved: Mapping[tuple[str, int], str],
    part: coverage_raw_reuse.CoveragePart | None,
    collector: Path,
    before: Mapping[str, object] | Exception,
) -> gate_registry.CoveredTests:
    """The language's covered run as the proof its approved ordinary test rows reuse."""
    proof = _execution_proof(inputs, part, collector)

    def require_same_context() -> None:
        if isinstance(before, Exception):
            raise before
        current = coverage_observations.current_reuse_context(
            inputs.state.root, child_environment=inputs.state.environment
        )
        coverage_observations.validate_reuse_context(before, current)

    return gate_registry.CoveredTests(approved, proof, require_same_context)
