"""Exact controls for the stamped Rust raw-report lifecycle."""

from __future__ import annotations

import gzip
import hashlib
import os
import stat
from dataclasses import dataclass
from pathlib import Path

import pytest
from kamerton_quality.coverage_evidence import coverage_observations, coverage_raw_bindings
from kamerton_quality.coverage_execution import (
    coverage_execution,
    coverage_failure,
    coverage_round_state,
)
from kamerton_quality.coverage_rust import coverage_rust, coverage_rust_lifecycle

from tools.quality.tests.coverage_core.coverage_core_test_support import install_decision

_FIXTURE_ROOT = Path(__file__).parents[1] / "fixtures/coverage/rust-raw-lifecycle"
_INPUT_SHA256 = "b" * 64


def _bind_reuse_context(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        coverage_observations,
        "current_reuse_context",
        lambda _root, **_kwargs: {
            key: "a" * (40 if key.startswith("source_") else 64)
            for key in coverage_observations._REUSE_CONTEXT_FIELDS
        },
    )


@pytest.mark.parametrize("bridge", [False, True], ids=["Julia-native", "Julia-bridge"])
@pytest.mark.parametrize(
    ("active", "started"),
    [(True, True), (True, False), (False, True)],
    ids=["collected", "not-started", "not-active"],
)
def test_should_preserve_created_julia_raw_when_its_active_collection_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bridge: bool, active: bool, started: bool
) -> None:
    # Given: one Julia raw and an authenticated failed-round identity with explicit launch state.
    raw_path = (
        coverage_raw_bindings.JULIA_BRIDGE_RAW_PATH
        if bridge
        else coverage_raw_bindings.JULIA_RAW_PATH
    )
    raw = tmp_path / raw_path
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"retained Julia raw")
    attempt = tmp_path / "build/coverage/dotnet/failed" / _INPUT_SHA256 / "attempt-00000000"
    attempt.mkdir(parents=True)
    state = coverage_execution._RunState(
        tmp_path,
        coverage_execution.default_coverage_paths(tmp_path),
        {},
        True,
        journal_started=True,
        prebuild_sha256=_INPUT_SHA256,
        julia_active=active,
        julia_collection_started=started and not bridge,
        julia_bridge_collection_started=started and bridge,
    )
    monkeypatch.setattr(coverage_failure, "quarantine_round", lambda *_args: attempt)
    # When: the existing controlled failure lifecycle disposes only active, started collectors.
    coverage_rust_lifecycle.quarantine_after_failure(state, RuntimeError("collector failed"))
    # Then: a created raw is preserved byte-exactly at the orphan or untouched canonical name.
    if active and started:
        family = "julia-reactant-bridge" if bridge else "julia"
        orphan = tmp_path / f"build/coverage/{family}/failed/orphans" / _INPUT_SHA256 / attempt.name
        assert not raw.exists()
        assert (orphan / raw.name).read_bytes() == b"retained Julia raw"
    else:
        assert raw.read_bytes() == b"retained Julia raw"


@dataclass(frozen=True, slots=True)
class _ExecutedFixture:
    failure_sha256: str
    attempt_id: str
    raw_sha256: str
    byte_count: int
    mtime_ns: int


_REPEATED_FAILURE_SHA256 = "ee0af7b139dc69b10daeb2170f4fe31a8e092ce2cf79b2223ca131e3dcc8e946"
_REPEATED_FIXTURES = (
    _ExecutedFixture(
        _REPEATED_FAILURE_SHA256,
        "attempt-00000000",
        "6249a03051b72f00c8d1f691cca26c38d3ffc742f14eb42fab8e3e74ba5096e5",
        87563,
        1788080463570682689,
    ),
    _ExecutedFixture(
        _REPEATED_FAILURE_SHA256,
        "attempt-00000001",
        "1fbe195fd6dc21459f9b9f514cc7a6a5cf7c3ef0e2baf186caf8d94c197d95c6",
        87656,
        1788111699562347566,
    ),
)


@pytest.mark.parametrize(
    "fixture",
    (
        pytest.param(
            _ExecutedFixture(
                "ee0af7b139dc69b10daeb2170f4fe31a8e092ce2cf79b2223ca131e3dcc8e946",
                "attempt-00000000",
                "6249a03051b72f00c8d1f691cca26c38d3ffc742f14eb42fab8e3e74ba5096e5",
                87563,
                1788080463570682689,
            ),
            id="aborted-round-1",
        ),
        pytest.param(
            _ExecutedFixture(
                "cddca0ce08a3e26cc777a3c89f61e93152e5932d5074b80007af7911268af07f",
                "attempt-00000000",
                "1fbe195fd6dc21459f9b9f514cc7a6a5cf7c3ef0e2baf186caf8d94c197d95c6",
                87656,
                1788111699562347566,
            ),
            id="aborted-round-2",
        ),
    ),
)
def test_should_preserve_raw_when_controlled_round_is_aborted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fixture: _ExecutedFixture,
) -> None:
    # Given: one exact executed orphan fixture and a controlled official-round state
    install_decision(tmp_path)
    _bind_reuse_context(monkeypatch)
    payload = gzip.decompress((_FIXTURE_ROOT / f"{fixture.raw_sha256}.json.gz").read_bytes())
    assert (len(payload), hashlib.sha256(payload).hexdigest()) == (
        fixture.byte_count,
        fixture.raw_sha256,
    )
    raw = tmp_path / coverage_rust.RUST_RAW_PATH
    state = coverage_execution._RunState(
        tmp_path,
        coverage_execution.default_coverage_paths(tmp_path),
        {},
        True,
        bound=(_INPUT_SHA256, {}),
        journal_started=True,
        prebuild_sha256=_INPUT_SHA256,
        rust_active=True,
    )
    command = {"argv": ["fixture"], "expected_exit": 0, "id": "rust_llvm_cov_json"}
    attempt = (
        tmp_path / "build/coverage/dotnet/failed" / fixture.failure_sha256 / fixture.attempt_id
    )
    attempt.mkdir(parents=True)
    monkeypatch.setattr(coverage_failure, "recover_round", lambda _root: None)
    monkeypatch.setattr(coverage_execution, "_prepare_run", lambda _root: (state, (command,)))
    monkeypatch.setattr(coverage_execution, "_initialize_dotnet_round", lambda *_args: None)
    monkeypatch.setattr(coverage_execution, "_before_command", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(coverage_failure, "quarantine_round", lambda *_args: attempt)

    def abort_after_raw(*_args: object, **_kwargs: object) -> tuple[tuple[str, ...], int]:
        raw.parent.mkdir(parents=True)
        raw.write_bytes(payload)
        os.utime(raw, ns=(fixture.mtime_ns, fixture.mtime_ns))
        raise KeyboardInterrupt

    monkeypatch.setattr(coverage_execution, "_launch_command", abort_after_raw)
    # When: the round terminates through the finally-capable controlled-abort path
    with pytest.raises(KeyboardInterrupt):
        coverage_execution.run_execute(tmp_path)
    # Then: the exact raw moves losslessly to the create-once diagnosis-only orphan
    orphan = (
        tmp_path
        / "build/coverage/rust/failed/orphans"
        / fixture.failure_sha256
        / fixture.attempt_id
        / raw.name
    )
    assert not raw.exists()
    assert (orphan.stat().st_size, orphan.stat().st_mtime_ns) == (
        fixture.byte_count,
        fixture.mtime_ns,
    )
    assert hashlib.sha256(orphan.read_bytes()).hexdigest() == fixture.raw_sha256


def test_should_preserve_both_raws_when_identical_failure_repeats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: two controlled rounds with one failure identity and successive .NET attempts
    install_decision(tmp_path)
    _bind_reuse_context(monkeypatch)
    fixtures = _REPEATED_FIXTURES
    payloads = tuple(
        gzip.decompress((_FIXTURE_ROOT / f"{fixture.raw_sha256}.json.gz").read_bytes())
        for fixture in fixtures
    )
    raw = tmp_path / coverage_rust.RUST_RAW_PATH
    command = {"argv": ["fixture"], "expected_exit": 0, "id": "rust_llvm_cov_json"}
    attempts = tuple(
        tmp_path / "build/coverage/dotnet/failed" / fixture.failure_sha256 / fixture.attempt_id
        for fixture in fixtures
    )
    for attempt in attempts:
        attempt.mkdir(parents=True)
    attempt_iterator = iter(attempts)
    payload_index = 0

    def prepare(
        _root: Path,
    ) -> tuple[coverage_execution._RunState, tuple[dict[str, object], ...]]:
        return (
            coverage_execution._RunState(
                tmp_path,
                coverage_execution.default_coverage_paths(tmp_path),
                {},
                True,
                bound=(_INPUT_SHA256, {}),
                journal_started=True,
                prebuild_sha256=_INPUT_SHA256,
                rust_active=True,
            ),
            (command,),
        )

    def abort_after_raw(*_args: object, **_kwargs: object) -> tuple[tuple[str, ...], int]:
        nonlocal payload_index
        fixture = fixtures[payload_index]
        assert fixture.attempt_id == attempts[payload_index].name
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(payloads[payload_index])
        os.utime(raw, ns=(fixture.mtime_ns, fixture.mtime_ns))
        payload_index += 1
        raise KeyboardInterrupt

    monkeypatch.setattr(coverage_failure, "recover_round", lambda _root: None)
    monkeypatch.setattr(coverage_execution, "_prepare_run", prepare)
    monkeypatch.setattr(coverage_execution, "_initialize_dotnet_round", lambda *_args: None)
    monkeypatch.setattr(coverage_execution, "_before_command", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(coverage_execution, "_launch_command", abort_after_raw)
    monkeypatch.setattr(coverage_failure, "quarantine_round", lambda *_args: next(attempt_iterator))
    # When: both rounds terminate through the controlled-abort path
    for expected_index in range(len(fixtures)):
        with pytest.raises(KeyboardInterrupt):
            coverage_execution.run_execute(tmp_path)
        # Then: each attempt owns its exact raw and never overwrites its predecessor
        assert not raw.exists()
        for retained_index in range(expected_index + 1):
            fixture = fixtures[retained_index]
            orphan = (
                tmp_path
                / "build/coverage/rust/failed/orphans"
                / fixture.failure_sha256
                / fixture.attempt_id
                / raw.name
            )
            assert (orphan.stat().st_size, orphan.stat().st_mtime_ns) == (
                fixture.byte_count,
                fixture.mtime_ns,
            )
            assert hashlib.sha256(orphan.read_bytes()).hexdigest() == fixture.raw_sha256


def test_should_preserve_both_names_when_orphan_destination_collides(tmp_path: Path) -> None:
    # Given: a pending raw and independently existing evidence at the same destination
    failure_sha256 = "d" * 64
    attempt_id = "attempt-00000000"
    raw = tmp_path / coverage_rust.RUST_RAW_PATH
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"pending-raw")
    destination = (
        tmp_path / "build/coverage/rust/failed/orphans" / failure_sha256 / attempt_id / raw.name
    )
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"existing-evidence")
    # When: create-once publication meets the occupied destination
    with pytest.raises(
        coverage_rust_lifecycle.RustRawLifecycleError,
        match="destination already exists",
    ):
        coverage_rust_lifecycle.quarantine_raw(tmp_path, failure_sha256, attempt_id)
    # Then: neither the canonical raw nor the existing evidence is overwritten
    assert raw.read_bytes() == b"pending-raw"
    assert destination.read_bytes() == b"existing-evidence"


def test_should_fsync_each_publication_boundary_when_raw_is_quarantined(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a fresh raw and observers around every durability boundary
    failure_sha256 = "f" * 64
    attempt_id = "attempt-00000000"
    raw = tmp_path / coverage_rust.RUST_RAW_PATH
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"durable-raw")
    raw_inode = raw.stat().st_ino
    events: list[str] = []
    original_fsync = os.fsync
    original_link = os.link
    original_sync_directory = coverage_round_state.sync_directory

    def observe_fsync(descriptor: int) -> None:
        metadata = os.fstat(descriptor)
        if stat.S_ISREG(metadata.st_mode) and metadata.st_ino == raw_inode:
            events.append("raw-file")
        original_fsync(descriptor)

    def observe_link(source: Path, destination: Path, *, follow_symlinks: bool) -> None:
        events.append("link")
        original_link(source, destination, follow_symlinks=follow_symlinks)

    def observe_sync_directory(directory: Path) -> None:
        relative = directory.relative_to(tmp_path).as_posix()
        events.append(f"directory:{relative}:raw-exists={raw.exists()}")
        original_sync_directory(directory)

    monkeypatch.setattr(os, "fsync", observe_fsync)
    monkeypatch.setattr(os, "link", observe_link)
    monkeypatch.setattr(coverage_round_state, "sync_directory", observe_sync_directory)
    # When: the raw is published through the create-once hard-link transaction
    destination = coverage_rust_lifecycle.quarantine_raw(tmp_path, failure_sha256, attempt_id)
    # Then: data and each new directory precede link publication, which precedes removal
    assert destination is not None
    assert events == [
        "raw-file",
        "directory:.:raw-exists=True",
        "directory:build:raw-exists=True",
        "directory:build/coverage:raw-exists=True",
        "directory:build/coverage/rust:raw-exists=True",
        "directory:build/coverage/rust/failed:raw-exists=True",
        "directory:build/coverage/rust/failed/orphans:raw-exists=True",
        f"directory:build/coverage/rust/failed/orphans/{failure_sha256}:raw-exists=True",
        "link",
        f"directory:build/coverage/rust/failed/orphans/{failure_sha256}/{attempt_id}:raw-exists=True",
        "directory:build/coverage/rust:raw-exists=False",
    ]


@pytest.mark.parametrize(
    "unsafe_case",
    (
        pytest.param("failure", id="invalid-failure-identity"),
        pytest.param("attempt", id="invalid-attempt-identity"),
        pytest.param("raw_symlink", id="raw-symlink"),
        pytest.param("failure_symlink", id="failure-directory-symlink"),
        pytest.param("attempt_symlink", id="attempt-directory-symlink"),
    ),
)
def test_should_reject_unsafe_orphan_path_when_path_is_untrusted(
    tmp_path: Path,
    unsafe_case: str,
) -> None:
    # Given: one invalid identity or symlinked lifecycle path
    failure_sha256 = "e" * 64
    attempt_id = "attempt-00000000"
    raw = tmp_path / coverage_rust.RUST_RAW_PATH
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"pending-raw")
    if unsafe_case == "failure":
        failure_sha256 = "E" * 64
    elif unsafe_case == "attempt":
        attempt_id = "attempt-0000000x"
    elif unsafe_case == "raw_symlink":
        raw.unlink()
        outside = tmp_path / "outside-raw"
        outside.write_bytes(b"outside")
        raw.symlink_to(outside)
    else:
        outside = tmp_path / f"outside-{unsafe_case}"
        outside.mkdir()
        orphan_root = tmp_path / "build/coverage/rust/failed/orphans"
        orphan_root.mkdir(parents=True)
        if unsafe_case == "failure_symlink":
            (orphan_root / failure_sha256).symlink_to(outside, target_is_directory=True)
        else:
            failure_root = orphan_root / failure_sha256
            failure_root.mkdir()
            (failure_root / attempt_id).symlink_to(outside, target_is_directory=True)
    # When: controlled disposition validates the target
    with pytest.raises(coverage_rust_lifecycle.RustRawLifecycleError):
        coverage_rust_lifecycle.quarantine_raw(tmp_path, failure_sha256, attempt_id)
    # Then: the canonical name or its symlink remains for explicit diagnosis
    assert raw.exists() or raw.is_symlink()


def test_should_leave_raw_for_manual_recovery_when_hard_termination_precedes_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: Rust raw residue from a prior hard termination
    install_decision(tmp_path)
    monkeypatch.setattr(
        coverage_observations,
        "current_reuse_context",
        lambda _root, **_kwargs: {
            key: "a" * (40 if key.startswith("source_") else 64)
            for key in coverage_observations._REUSE_CONTEXT_FIELDS
        },
    )
    payload = b"hard-termination-residue"
    raw = tmp_path / coverage_rust.RUST_RAW_PATH
    raw.parent.mkdir(parents=True)
    raw.write_bytes(payload)
    command = {"argv": ["fixture"], "expected_exit": 0, "id": "rust_llvm_cov_json"}
    attempt = tmp_path / "build/coverage/dotnet/failed" / ("c" * 64) / "attempt-00000000"

    def prepare(_root: Path) -> tuple[coverage_execution._RunState, tuple[dict[str, object], ...]]:
        return (
            coverage_execution._RunState(
                tmp_path,
                coverage_execution.default_coverage_paths(tmp_path),
                {},
                True,
                bound=(_INPUT_SHA256, {}),
                journal_started=True,
                prebuild_sha256=_INPUT_SHA256,
                rust_active=True,
            ),
            (command,),
        )

    monkeypatch.setattr(coverage_failure, "recover_round", lambda _root: None)
    monkeypatch.setattr(coverage_execution, "_prepare_run", prepare)
    monkeypatch.setattr(coverage_execution, "_initialize_dotnet_round", lambda *_args: None)
    monkeypatch.setattr(coverage_failure, "quarantine_round", lambda *_args: attempt)
    # When: two successive starts encounter the same stale raw
    for _attempt_number in range(2):
        with pytest.raises(coverage_rust.RustStaleRawError):
            coverage_execution.run_execute(tmp_path)
        # Then: automatic controlled-failure disposition never consumes hard-kill residue
        assert raw.read_bytes() == payload
        assert not (tmp_path / "build/coverage/rust/failed/orphans").exists()
