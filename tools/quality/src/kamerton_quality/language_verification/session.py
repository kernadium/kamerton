"""Separate mandatory source/runtime admission from collector-specific preflight."""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

from kamerton_build.process_environment import caller_environment, environment

from ..coverage_core import coverage_artifacts
from ..coverage_core.coverage_gate import write_canonical_json
from ..coverage_dotnet import coverage_dotnet_build
from ..coverage_evidence import coverage_part_replay
from ..coverage_evidence import coverage_raw_reuse as reuse
from ..coverage_evidence.coverage_scope import FULL_COVERAGE_SCOPE, CoverageScope
from ..coverage_execution import coverage_execution as execution
from ..coverage_execution import coverage_execution_commands, coverage_failure, coverage_round_state
from ..coverage_execution import coverage_execution_dependencies as dependencies
from ..coverage_execution import coverage_execution_parallel as parallel
from ..development import development_runtime
from ..gate_registry import RegistryError, validate_quality_registry
from . import capture, refactoring


class AdmissionError(RegistryError):
    """No ordinary or covered child may bypass source/runtime/policy admission."""


@dataclass(frozen=True, slots=True)
class Session(capture.PartRunInputs):
    commands: tuple[Mapping[str, object], ...]
    integrity: reuse.CoveragePart | None = None
    coverage_failure: Mapping[str, object] | None = None
    coverage_policy: refactoring.Policy | None = None
    fail_fast: bool = False
    preflight_timings: Mapping[str, float] = field(default_factory=dict)

    def collects(self, language: str) -> bool:
        return self.coverage_policy is None or self.coverage_policy.enabled(language)

    @property
    def coverage_scope(self) -> CoverageScope:
        return (
            FULL_COVERAGE_SCOPE
            if self.coverage_policy is None
            else self.coverage_policy.coverage_scope
        )


def admit(root: Path, directory: Path) -> Session:
    """Caller owns machine supervision and the existing common outer lock."""
    try:
        components = validate_quality_registry(root / "spec/quality-gates.json", root)
        source = reuse.source_environment(root, os.environ)
        runtime = development_runtime.observe_runtime(root, components)
        if runtime is None or not runtime.observed():
            raise ValueError("current runtime observation is unavailable")
        policy = refactoring.load(root)
        commands: tuple[Mapping[str, object], ...]
        if policy.all_suspended:
            # A plain carrier only; no coverage activation, census, raw lifecycle or build.
            state = execution._RunState(
                root,
                execution.default_coverage_paths(root),
                environment(caller_environment(), root=root),
                False,
            )
            commands = ()
        else:
            coverage_part_replay.require_part_policy(root)
            state, commands = execution._prepare_environment(
                root,
                runner_environment={**os.environ, **source},
                scope=policy.coverage_scope,
            )
        return Session(
            state, runtime, source, (), directory, tuple(commands), coverage_policy=policy
        )
    except Exception as error:
        raise AdmissionError(
            f"source/runtime admission: {type(error).__name__}: {error}"
        ) from error


def _fresh_collection(current: Session) -> None:
    for relative in parallel._raw_paths().values():
        path = current.state.root / relative
        if path.exists() or path.is_symlink():
            raise ValueError(f"prior raw evidence requires lossless disposition: {relative}")
    if coverage_execution_commands.python_coverage_data_paths(
        current.state.root, current.state.environment["COVERAGE_FILE"]
    ):
        raise ValueError("prior Python database requires lossless disposition")


def prepare(current: Session) -> Session:
    """A collector-specific refusal stops collection, not independent ordinary suites."""
    state = current.state
    failure: Mapping[str, object] | None = None
    if current.coverage_policy is not None and current.coverage_policy.all_suspended:
        write_canonical_json(
            current.attempt / "preflight.json",
            {
                "commands": [],
                "failure": None,
                "coverage_status": refactoring.SUSPENDED,
                "coverage_collected": False,
            },
        )
        require_unchanged(current)
        return replace(current, coverage_failure=None)
    step = "coverage_round_recovery"
    try:
        coverage_failure.recover_round(state.root)
        step = "coverage_raw_freshness"
        _fresh_collection(current)
        step = "coverage_input_binding"
        execution._bind_run_input(state)
        if state.dotnet_active:
            step = "dotnet_round_initialization"
            execution._initialize_dotnet_round(state, current.commands)
        for command in current.commands:
            if command["id"] not in dependencies.preflight_command_ids(current.commands):
                continue
            step = str(command["id"])
            parallel._part_callbacks({}).prepare(state, command, False)
            began = time.monotonic()
            argv, status = execution._launch_command(state, command)
            elapsed = time.monotonic() - began
            timings = getattr(state, "command_timings", None)
            if isinstance(timings, dict):
                timings[step] = elapsed
            state.observations.append(
                {"id": command["id"], "argv": list(argv), "observed_exit": status}
            )
            execution._finish_command(state, command, status, False)
        step = "coverage_preflight_binding"
        execution.validate_execution_prerequisites(state.root, *execution._bound_input(state.bound))
    except Exception as error:
        failure = {"step": step, "error_type": type(error).__name__, "error": str(error)}
    preflight_timings = dict(getattr(state, "command_timings", {}))
    write_canonical_json(
        current.attempt / "preflight.json",
        {
            "commands": list(state.observations),
            "failure": failure,
            **({"command_timings": preflight_timings} if preflight_timings else {}),
        },
    )
    observed = replace(
        current,
        prefix=tuple(state.observations),
        coverage_failure=failure,
        preflight_timings=preflight_timings,
    )
    require_unchanged(observed)
    if failure is not None:
        return observed
    try:
        part, errors = capture.run_part(observed, "integrity", current.attempt / "integrity")
    except Exception as error:
        part, errors = None, (f"{type(error).__name__}: {error}",)
    require_unchanged(observed)
    if part is None:
        return replace(
            observed, coverage_failure={"step": "retain_current_integrity", "errors": list(errors)}
        )
    return replace(observed, integrity=part)


def require_unchanged(current: Session) -> development_runtime.RuntimeIdentity:
    try:
        root = current.state.root
        components = validate_quality_registry(root / "spec/quality-gates.json", root)
        after = development_runtime.observe_runtime(root, components)
        if reuse.source_environment(root, os.environ) != current.source or after != current.runtime:
            raise ValueError("source or runtime changed during execution")
        if after is None:
            raise ValueError("runtime became unavailable")
        return after
    except Exception as error:
        raise AdmissionError(str(error)) from error


def _retain_successful_preparation(
    current: Session, *, coverage: str = "retained_original_dotnet_pass"
) -> Mapping[str, object]:
    """Retain a successful forced build without pretending an old covered test ran again."""
    root = current.state.root
    coverage_round_state.require_safe_roots(root)
    journal = coverage_round_state.load(root)
    raw = root / coverage_artifacts.DOTNET_RAW_PATH
    temporary = coverage_round_state.temporary_path(root)
    if (
        current.integrity is None
        or current.coverage_failure is not None
        or journal["prebuild_input_sha256"] != current.state.prebuild_sha256
        or journal["observed_exits"] != {"restore": 0, "build": 0, "test": None}
        or raw.exists()
        or raw.is_symlink()
        or temporary.exists()
        or temporary.is_symlink()
    ):
        raise ValueError("retained .NET preparation is incomplete or has unowned raw output")
    sources = (
        *(
            root / coverage_dotnet_build.BUILD_ROOT / name
            for name in coverage_dotnet_build.BUILD_EVIDENCE_NAMES
        ),
        coverage_round_state.path(root),
    )
    retained = {path: capture._shared_build_record(current, path) for path in sources}
    for source, archive in retained.items():
        if source.is_symlink() or source.read_bytes() != archive.read_bytes():
            raise ValueError("retained .NET preparation bytes changed before disposition")
    if coverage_round_state.load(root) != journal or raw.exists() or raw.is_symlink():
        raise ValueError("retained .NET preparation journal changed before disposition")
    records = {
        source.relative_to(root).as_posix(): {
            "path": str(archive),
            "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        }
        for source, archive in retained.items()
    }
    for source in sources:
        source.unlink()
    coverage_round_state.sync_directory(root / coverage_dotnet_build.BUILD_ROOT)
    return {
        "status": "retained_successful_preparation",
        "coverage": coverage,
        "records": records,
    }


def finish_owned_round(
    current: Session,
    *,
    dotnet_collected: bool,
    dotnet_retained: bool = False,
    dotnet_suspended: bool = False,
) -> Mapping[str, object]:
    """Only dispose this invocation's active journal, never historical attempt directories."""
    state = current.state
    if not state.journal_started:
        return {"status": "not_started"}
    if dotnet_collected:
        coverage_failure.clear_successful_round(state.root)
        return {"status": "cleared_owned_current_dotnet_round"}
    if dotnet_retained:
        return _retain_successful_preparation(current)
    if dotnet_suspended:
        return _retain_successful_preparation(current, coverage=refactoring.SUSPENDED)
    attempt = coverage_failure.quarantine_round(
        state.root, state.prebuild_sha256, state.failure_exits
    )
    return {"status": "retained_owned_incomplete_round", "path": str(attempt)}
