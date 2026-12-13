"""Observe the current verification exit and finish its temporary result."""

from __future__ import annotations

import errno
import fcntl
import os
import stat
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from ..coverage_core import coverage_artifacts
from ..coverage_core.coverage_gate import CoverageError, canonical_json_bytes
from ..coverage_cpp import coverage_cpp, coverage_cpp_input
from ..coverage_julia import coverage_julia, coverage_julia_bridge, coverage_julia_input
from ..coverage_rust import coverage_rust, coverage_rust_input
from ..gate_registry import load_json_object
from . import coverage_round_state

_OUTER_RUN_LOCK = Path("build/kamerton-coverage-execute.lock")


@dataclass(frozen=True, slots=True)
class _FreshRaw:
    """A raw report that must be absent before its command and is consumed once published."""

    cli_input: str
    raw_path: str
    retained_name: str
    label: str


_FRESH_RAWS = (
    _FreshRaw(
        coverage_julia.JULIA_CLI_INPUT,
        coverage_julia.JULIA_RAW_PATH,
        coverage_julia.JULIA_RETAINED_NAME,
        "Julia",
    ),
    _FreshRaw(
        coverage_julia_input.JULIA_BRIDGE_CLI_INPUT,
        coverage_julia_bridge.BRIDGE_RAW_PATH,
        coverage_julia_bridge.BRIDGE_RETAINED_NAME,
        "Julia bridge",
    ),
    _FreshRaw(
        coverage_artifacts.PYTHON_CANONICAL_SUITE_CLI_INPUT,
        coverage_artifacts.PYTHON_CANONICAL_SUITE_RAW_PATH,
        coverage_artifacts.PYTHON_CANONICAL_SUITE_RETAINED_NAME,
        "canonical-suite",
    ),
    _FreshRaw(
        coverage_rust_input.RUST_CLI_INPUT,
        coverage_rust.RUST_RAW_PATH,
        coverage_rust.RUST_RETAINED_NAME,
        "Rust",
    ),
    _FreshRaw(
        coverage_cpp_input.CPP_CLI_INPUT,
        coverage_cpp.CPP_RAW_PATH,
        coverage_cpp.CPP_RETAINED_NAME,
        "C++",
    ),
)


class CoverageOuterRunActiveError(CoverageError):
    """A second coverage executor attempted to recover a live outer run."""

    def __init__(self) -> None:
        super().__init__("COV001_COMMAND_FAILED", "another coverage outer run is active")


def _require_lock_parent(root: Path) -> Path:
    current = root
    for part in _OUTER_RUN_LOCK.parent.parts:
        current /= part
        try:
            current.mkdir(exist_ok=True)
        except OSError as error:
            raise CoverageError(
                "COV001_COMMAND_FAILED", "coverage outer-run lock path is unsafe"
            ) from error
        if current.is_symlink() or not current.is_dir():
            raise CoverageError("COV001_COMMAND_FAILED", "coverage outer-run lock path is unsafe")
    return current


@contextmanager
def outer_run_lock(root: Path) -> Iterator[None]:
    """Hold the repository-wide nonblocking lock before any failed-round recovery."""

    coverage_round_state.require_safe_roots(root)
    _require_lock_parent(root)
    lock_path = root / _OUTER_RUN_LOCK
    try:
        descriptor = os.open(
            lock_path,
            os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW,
            0o600,
        )
    except OSError as error:
        raise CoverageError(
            "COV001_COMMAND_FAILED", "coverage outer-run lock cannot be opened"
        ) from error
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise CoverageError("COV001_COMMAND_FAILED", "coverage outer-run lock is not regular")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in {errno.EACCES, errno.EAGAIN}:
                raise CoverageOuterRunActiveError from error
            raise CoverageError(
                "COV001_COMMAND_FAILED", "coverage outer-run lock cannot be acquired"
            ) from error
        yield
    finally:
        os.close(descriptor)


def raw_coverage_binding(
    root: Path,
    dotnet_active: bool = False,
    rust_active: bool = False,
    canonical_suite_active: bool = False,
    extra_languages: Sequence[str] = (),
) -> Mapping[str, object]:
    try:
        return coverage_artifacts.receipt_raw_binding(
            root, dotnet_active, rust_active, canonical_suite_active, extra_languages
        )
    except coverage_artifacts.CoverageArtifactError as error:
        raise CoverageError("COV001_TAMPERED_RAW", str(error)) from error


def require_canonical_suite_raw_absent(root: Path) -> None:
    """Refuse a canonical-suite report that exists before its collection command runs."""

    try:
        coverage_artifacts.require_canonical_suite_raw_absent(root)
    except coverage_artifacts.CoverageArtifactError as error:
        raise CoverageError("COV001_TAMPERED_RAW", str(error)) from error


def updated_raw_binding(
    root: Path, command_id: object, current: Mapping[str, object] | None
) -> Mapping[str, object] | None:
    try:
        return coverage_artifacts.updated_raw_binding(root, command_id, current)
    except coverage_artifacts.CoverageArtifactError as error:
        raise CoverageError("COV001_TAMPERED_RAW", str(error)) from error


def finalize_outer_observation(
    root: Path,
    input_sha256: str,
    command: Mapping[str, object],
    observed_exit: int,
) -> Path:
    """Authenticate the outer verify exit, then publish the staged evidence atomically."""

    output_root = root / "build/coverage/results"
    coverage_artifacts.validate_output_root(root, output_root)
    final = output_root / input_sha256
    pending = root / "build/coverage/evidence-pending" / input_sha256
    evidence = final if final.is_dir() and not final.is_symlink() else pending
    if evidence.is_symlink() or not evidence.is_dir():
        raise CoverageError("COV001_TAMPERED_RAW", "staged evidence directory is absent")
    argv = command.get("argv")
    inputs = tuple(argv) if isinstance(argv, list) else ()
    dotnet_active = coverage_artifacts.DOTNET_CLI_INPUT in inputs
    consumed = tuple(row for row in _FRESH_RAWS if row.cli_input in inputs)
    extras = tuple(row.retained_name for row in consumed)
    try:
        coverage_artifacts.validate_replay_evidence(evidence, dotnet_active, extras)
    except coverage_artifacts.CoverageArtifactError as error:
        raise CoverageError("COV001_TAMPERED_RAW", str(error)) from error
    report_path = evidence / "coverage-report.json"
    document = dict(load_json_object(report_path))
    execution = document.get("execution")
    if not isinstance(execution, dict):
        raise CoverageError("COV001_TAMPERED_RAW", "normalized execution is absent")
    boundary = execution.get("self_verifying_command")
    if not isinstance(boundary, dict):
        raise CoverageError("COV001_TAMPERED_RAW", "verify observation boundary is absent")
    valid = (
        boundary.get("argv") == command.get("argv")
        and boundary.get("id") == command.get("id")
        and observed_exit == command.get("expected_exit")
    )
    if not valid or (evidence == final and boundary.get("observed_exit") != observed_exit):
        raise CoverageError("COV001_COMMAND_FAILED", "outer verify observation differs")
    if evidence == final:
        return final
    if "observed_exit" in boundary:
        raise CoverageError("COV001_TAMPERED_RAW", "staged outer exit is prepopulated")
    boundary["observed_exit"] = observed_exit
    execution["self_verifying_command"] = boundary
    document["execution"] = execution
    report_path.write_bytes(canonical_json_bytes(document))
    coverage_artifacts.write_sums(
        evidence,
        (
            *coverage_artifacts.retained_payloads(evidence, dotnet_active),
            *(evidence / name for name in extras),
        ),
    )
    output_root.mkdir(parents=True, exist_ok=True)
    if final.exists() or final.is_symlink():
        raise CoverageError(
            "COV001_STALE_INTEGRITY_RECEIPT", "current coverage result already exists"
        )
    evidence.rename(final)
    retained = final
    for row in consumed:
        _consume_published_raw(root / row.raw_path, retained / row.retained_name, row.label)
    return retained


def _consume_published_raw(raw: Path, retained_raw: Path, label: str) -> None:
    """Remove a fresh-only raw once its published copy is byte-identical."""

    if (
        raw.is_symlink()
        or not raw.is_file()
        or retained_raw.is_symlink()
        or not retained_raw.is_file()
        or raw.read_bytes() != retained_raw.read_bytes()
    ):
        raise CoverageError("COV001_TAMPERED_RAW", f"retained {label} coverage differs")
    raw.unlink()


__all__ = [
    "finalize_outer_observation",
    "raw_coverage_binding",
    "require_canonical_suite_raw_absent",
    "updated_raw_binding",
]
