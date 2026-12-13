"""Lossless controlled-failure disposition for the fresh-only coverage raw reports.

The Rust report, the canonical suite's Python report and the C++ export must be absent
before their collection commands. A failed round moves
a created one to a create-once, diagnosis-only orphan path so the next round can start.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..coverage_evidence import coverage_raw_bindings
from ..coverage_execution import coverage_failure, coverage_round_state
from . import coverage_rust

_DOTNET_FAILED_ROOT = Path("build/coverage/dotnet/failed")
_ORPHAN_ROOT = Path("build/coverage/rust/failed/orphans")
_CANONICAL_SUITE_ORPHAN_ROOT = Path("build/coverage/python/failed/orphans")
_CPP_ORPHAN_ROOT = Path("build/coverage/cpp/failed/orphans")
_JULIA_ORPHAN_ROOT = Path("build/coverage/julia/failed/orphans")
_JULIA_BRIDGE_ORPHAN_ROOT = Path("build/coverage/julia-reactant-bridge/failed/orphans")
_DIGEST_LENGTH = 64
_ATTEMPT_DIGITS = 8
_HEX = frozenset("0123456789abcdef")
_DECIMAL = frozenset("0123456789")


class RustRawLifecycleError(RuntimeError):
    """The controlled disposition of a fresh-only raw could not complete losslessly."""


@dataclass(frozen=True, slots=True)
class _FreshRaw:
    raw_path: str
    orphan_root: Path
    label: str


_RUST = _FreshRaw(coverage_rust.RUST_RAW_PATH, _ORPHAN_ROOT, "Rust")
_CANONICAL_SUITE = _FreshRaw(
    coverage_raw_bindings.PYTHON_CANONICAL_SUITE_RAW_PATH,
    _CANONICAL_SUITE_ORPHAN_ROOT,
    "canonical-suite",
)
_CPP = _FreshRaw(coverage_raw_bindings.CPP_RAW_PATH, _CPP_ORPHAN_ROOT, "C++")
_JULIA = _FreshRaw(coverage_raw_bindings.JULIA_RAW_PATH, _JULIA_ORPHAN_ROOT, "Julia")
_JULIA_BRIDGE = _FreshRaw(
    coverage_raw_bindings.JULIA_BRIDGE_RAW_PATH, _JULIA_BRIDGE_ORPHAN_ROOT, "Julia bridge"
)


class _FailureRoundState(Protocol):
    root: Path
    dotnet_active: bool
    journal_started: bool
    prebuild_sha256: str
    failure_exits: dict[str, int | None]
    rust_active: bool
    rust_collection_started: bool
    canonical_suite_active: bool
    canonical_suite_collection_started: bool
    cpp_active: bool
    cpp_collection_started: bool
    julia_active: bool
    julia_collection_started: bool
    julia_bridge_collection_started: bool


def _require_failure_identity(failure_sha256: str, label: str) -> None:
    if len(failure_sha256) != _DIGEST_LENGTH or set(failure_sha256) - _HEX:
        raise RustRawLifecycleError(f"{label} raw failure identity is invalid")


def _require_attempt_identity(attempt_id: str, label: str) -> None:
    prefix = "attempt-"
    digits = attempt_id.removeprefix(prefix)
    if (
        not attempt_id.startswith(prefix)
        or len(digits) != _ATTEMPT_DIGITS
        or not digits
        or set(digits) - _DECIMAL
    ):
        raise RustRawLifecycleError(f"{label} raw attempt identity is invalid")


def _create_safe_directory(root: Path, relative: Path, label: str) -> Path:
    current = root
    for part in relative.parts:
        current /= part
        try:
            current.mkdir(exist_ok=True)
        except OSError as error:
            raise RustRawLifecycleError(
                f"{label} raw orphan directory cannot be created"
            ) from error
        if current.is_symlink() or not current.is_dir():
            raise RustRawLifecycleError(f"{label} raw orphan directory is unsafe")
        _sync_directory(current.parent, f"{label} raw orphan directory is not durable")
    return current


def _sync_directory(directory: Path, message: str) -> None:
    try:
        coverage_round_state.sync_directory(directory)
    except OSError as error:
        raise RustRawLifecycleError(message) from error


@contextmanager
def _durable_regular_raw(raw: Path, label: str) -> Iterator[os.stat_result]:
    try:
        descriptor = os.open(raw, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    except OSError as error:
        raise RustRawLifecycleError(f"{label} coverage raw cannot be opened safely") from error
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise RustRawLifecycleError(f"{label} coverage raw is unsafe")
        try:
            os.fsync(descriptor)
        except OSError as error:
            raise RustRawLifecycleError(f"{label} coverage raw is not durable") from error
        yield metadata
    finally:
        os.close(descriptor)


def _require_link_identity(path: Path, expected: os.stat_result, label: str) -> None:
    try:
        actual = path.stat(follow_symlinks=False)
    except OSError as error:
        raise RustRawLifecycleError(f"{label} raw orphan link cannot be authenticated") from error
    if not stat.S_ISREG(actual.st_mode) or (actual.st_dev, actual.st_ino) != (
        expected.st_dev,
        expected.st_ino,
    ):
        raise RustRawLifecycleError(f"{label} raw orphan link identity differs")


def _require_returned_attempt(root: Path, attempt: Path) -> tuple[str, str]:
    failure_sha256 = attempt.parent.name
    attempt_id = attempt.name
    _require_failure_identity(failure_sha256, "coverage")
    _require_attempt_identity(attempt_id, "coverage")
    expected = root / _DOTNET_FAILED_ROOT / failure_sha256 / attempt_id
    if attempt != expected or attempt.is_symlink() or not attempt.is_dir():
        raise RustRawLifecycleError("failed-round attempt path is unsafe")
    return failure_sha256, attempt_id


def _quarantine(
    subject: _FreshRaw, root: Path, failure_sha256: str, attempt_id: str
) -> Path | None:
    label = subject.label
    raw = root / subject.raw_path
    if not raw.exists() and not raw.is_symlink():
        return None
    _require_failure_identity(failure_sha256, label)
    _require_attempt_identity(attempt_id, label)
    if raw.is_symlink() or not raw.is_file():
        raise RustRawLifecycleError(f"{label} coverage raw is unsafe")
    with _durable_regular_raw(raw, label) as raw_metadata:
        orphan = _create_safe_directory(
            root, subject.orphan_root / failure_sha256 / attempt_id, label
        )
        destination = orphan / raw.name
        try:
            # link(2) is the no-replace publication primitive. A crash after this link but
            # before unlink leaves both names, so evidence survives and stale-raw refusal fires.
            os.link(raw, destination, follow_symlinks=False)
        except FileExistsError as error:
            raise RustRawLifecycleError(f"{label} raw orphan destination already exists") from error
        except OSError as error:
            raise RustRawLifecycleError(f"{label} raw orphan publication failed") from error
        _require_link_identity(raw, raw_metadata, label)
        _require_link_identity(destination, raw_metadata, label)
        _sync_directory(orphan, f"{label} raw orphan destination is not durable")
        raw.unlink()
        _sync_directory(raw.parent, f"{label} raw source removal is not durable")
    return destination


def quarantine_raw(root: Path, failure_sha256: str, attempt_id: str) -> Path | None:
    """Publish a created Rust raw at its create-once diagnosis-only orphan path."""

    return _quarantine(_RUST, root, failure_sha256, attempt_id)


def quarantine_canonical_suite_raw(root: Path, failure_sha256: str, attempt_id: str) -> Path | None:
    """Publish a created canonical-suite raw at its create-once diagnosis-only orphan path."""

    return _quarantine(_CANONICAL_SUITE, root, failure_sha256, attempt_id)


def quarantine_cpp_raw(root: Path, failure_sha256: str, attempt_id: str) -> Path | None:
    """Publish a created C++ export at its create-once diagnosis-only orphan path."""

    return _quarantine(_CPP, root, failure_sha256, attempt_id)


def quarantine_after_failure(state: _FailureRoundState, error: BaseException) -> None:
    """Apply the existing failed-round identity, then dispose each created fresh-only raw."""

    if not state.dotnet_active or not state.journal_started:
        return
    try:
        attempt = coverage_failure.quarantine_round(
            state.root, state.prebuild_sha256, state.failure_exits
        )
        candidates = (
            (
                _CANONICAL_SUITE,
                state.canonical_suite_active,
                state.canonical_suite_collection_started,
            ),
            (_RUST, state.rust_active, state.rust_collection_started),
            (_CPP, state.cpp_active, state.cpp_collection_started),
            (_JULIA, state.julia_active, state.julia_collection_started),
            (_JULIA_BRIDGE, state.julia_active, state.julia_bridge_collection_started),
        )
        created = tuple(subject for subject, active, started in candidates if active and started)
        if created:
            failure_sha256, attempt_id = _require_returned_attempt(state.root, attempt)
            for subject in created:
                _quarantine(subject, state.root, failure_sha256, attempt_id)
    except Exception as quarantine_error:
        raise quarantine_error from error


__all__ = [
    "RustRawLifecycleError",
    "quarantine_after_failure",
    "quarantine_canonical_suite_raw",
    "quarantine_cpp_raw",
    "quarantine_raw",
]
