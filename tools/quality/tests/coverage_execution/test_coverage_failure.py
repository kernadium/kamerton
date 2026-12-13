"""Focused recovery tests for failed COV-001 .NET coverage rounds."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785
from kamerton_build import dotnet_stamp
from kamerton_quality.coverage_core import coverage_artifacts, coverage_gate
from kamerton_quality.coverage_dotnet import coverage_dotnet, coverage_dotnet_build
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.coverage_execution import (
    coverage_environment,
    coverage_execution,
    coverage_failure,
    coverage_round_state,
)
from kamerton_quality.coverage_rust import coverage_rust

from tools.quality.tests.coverage_core.coverage_core_test_support import install_decision

_INPUT_SHA256 = "a" * 64
_SDK_VERSION = "11.0.100"


def _command(command_id: str) -> dict[str, object]:
    return {"argv": ["fixture", command_id], "expected_exit": 0, "id": command_id}


def _dotnet_commands() -> tuple[dict[str, object], ...]:
    return tuple(
        _command(command_id)
        for command_id in (
            "dotnet_restore_locked",
            "dotnet_build_release",
            "dotnet_coverlet_data_types_json",
            "dotnet_coverlet_educational_json",
            "dotnet_coverlet_optimized_json",
            "dotnet_coverlet_random_number_generation_json",
            "dotnet_coverlet_tensorpack_json",
        )
    )


def _write_round_artifacts(root: Path) -> dict[str, bytes]:
    payloads = {"coverlet.json": b'{"fixture":true}'}
    payloads.update(
        {name: f"fixture {name}\n".encode() for name in coverage_dotnet_build.BUILD_EVIDENCE_NAMES}
    )
    for name, content in payloads.items():
        path = (
            root / coverage_artifacts.DOTNET_RAW_PATH
            if name == "coverlet.json"
            else root / coverage_dotnet_build.BUILD_ROOT / name
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return payloads


def test_should_move_failed_round_when_attempt_recovery_is_interrupted(tmp_path: Path) -> None:
    # Given: failed-round artifacts and failing command exit statuses
    payloads = _write_round_artifacts(tmp_path)
    exits = {"build": 0, "restore": 0, "test": 7}
    # When: one round is quarantined, recovery is interrupted, and another is quarantined
    first = coverage_failure.quarantine_round(tmp_path, _INPUT_SHA256, exits)
    manifest = (first / "failure.json").read_bytes()
    moved = first / "dotnet-build.stdout"
    canonical = tmp_path / coverage_dotnet_build.BUILD_ROOT / moved.name
    moved.rename(canonical)
    coverage_failure.recover_incomplete(tmp_path)
    _write_round_artifacts(tmp_path)
    second = coverage_failure.quarantine_round(tmp_path, _INPUT_SHA256, exits)
    # Then: both attempts retain their artifacts under consecutive identities
    assert first.parent.name == hashlib.sha256(manifest).hexdigest()
    assert (first.name, second.name) == ("attempt-00000000", "attempt-00000001")
    assert all((first / name).read_bytes() == content for name, content in payloads.items())
    assert all((second / name).read_bytes() == content for name, content in payloads.items())
    assert not canonical.exists()


def test_should_quarantine_interrupted_round_when_journal_remains(tmp_path: Path) -> None:
    # Given: an unfinished round journal with one recorded exit and raw artifacts
    coverage_failure.begin_round(tmp_path, _INPUT_SHA256, _dotnet_commands())
    coverage_failure.record_exit(tmp_path, "restore", 0)
    payloads = _write_round_artifacts(tmp_path)
    # When: interrupted-round recovery is invoked twice
    coverage_failure.recover_round(tmp_path)
    coverage_failure.recover_round(tmp_path)
    # Then: recovery idempotently produces one complete quarantine attempt
    attempts = tuple((tmp_path / coverage_dotnet_build.BUILD_ROOT / "failed").glob("*/attempt-*"))
    assert len(attempts) == 1
    manifest = json.loads((attempts[0] / "failure.json").read_bytes())
    assert manifest["observed_exits"] == {"build": None, "restore": 0, "test": None}
    assert {row["name"] for row in manifest["artifacts"]} == set(payloads)
    assert (attempts[0] / coverage_round_state.ROUND_STATE_NAME).is_file()
    assert coverage_failure.round_residue(tmp_path) == ()


def test_should_promote_recorded_exit_when_update_was_fsynced_before_kill(tmp_path: Path) -> None:
    # Given: a durable temporary journal containing one newly recorded exit
    coverage_failure.begin_round(tmp_path, _INPUT_SHA256, _dotnet_commands())
    pending = dict(coverage_round_state.load(tmp_path))
    pending["observed_exits"] = {"build": None, "restore": 7, "test": None}
    temporary = coverage_round_state.temporary_path(tmp_path)
    temporary.write_bytes(rfc8785.dumps(cast(Any, pending)))
    # When: temporary round state is recovered
    coverage_round_state.recover_temporary(tmp_path)
    # Then: the single valid exit transition is promoted to canonical state
    assert coverage_round_state.load(tmp_path)["observed_exits"] == pending["observed_exits"]


def test_should_reject_pending_transition_when_multiple_exits_advance(tmp_path: Path) -> None:
    # Given: temporary round state that advances multiple command exits at once
    coverage_failure.begin_round(tmp_path, _INPUT_SHA256, _dotnet_commands())
    pending = dict(coverage_round_state.load(tmp_path))
    pending["observed_exits"] = {"build": 0, "restore": 0, "test": None}
    temporary = coverage_round_state.temporary_path(tmp_path)
    temporary.write_bytes(rfc8785.dumps(cast(Any, pending)))
    # When: the invalid temporary transition is recovered
    with pytest.raises(coverage_dotnet_build.DotnetBuildError, match="exit transition"):
        # Then: recovery rejects the transition and preserves canonical exits
        coverage_round_state.recover_temporary(tmp_path)
    assert coverage_round_state.load(tmp_path)["observed_exits"] == {
        "build": None,
        "restore": None,
        "test": None,
    }


def test_should_finish_manifest_link_when_killed_before_temp_unlink(tmp_path: Path) -> None:
    # Given: a published manifest left under its pending name with a temporary link
    _write_round_artifacts(tmp_path)
    final = coverage_failure.quarantine_round(
        tmp_path, _INPUT_SHA256, {"build": 0, "restore": 0, "test": 7}
    )
    pending = final.with_name(f"{final.name}.pending")
    final.rename(pending)
    (pending / ".failure.json.pending").hardlink_to(pending / "failure.json")
    # When: incomplete quarantine publication is recovered
    coverage_failure.recover_incomplete(tmp_path)
    # Then: the final attempt is restored and temporary names are removed
    assert final.is_dir()
    assert not pending.exists()
    assert not (final / ".failure.json.pending").exists()


def test_should_discard_partial_manifest_when_killed_before_publication(tmp_path: Path) -> None:
    # Given: an unpublished quarantine attempt with a partial manifest
    pending = (
        tmp_path
        / coverage_dotnet_build.BUILD_ROOT
        / "failed"
        / ("b" * 64)
        / "attempt-00000000.pending"
    )
    pending.mkdir(parents=True)
    (pending / ".failure.json.pending").write_bytes(b'{"partial"')
    # When: incomplete quarantine publication is recovered
    coverage_failure.recover_incomplete(tmp_path)
    # Then: the partial pending attempt is discarded
    assert not pending.exists()


def test_should_preserve_orphan_when_canonical_log_has_no_journal(tmp_path: Path) -> None:
    # Given: an orphaned canonical log without a round journal
    log = tmp_path / coverage_dotnet_build.BUILD_ROOT / "dotnet-build.stderr"
    log.parent.mkdir(parents=True)
    log.write_bytes(b"orphan fixture")
    # When: round recovery inspects the residue
    with pytest.raises(coverage_dotnet_build.DotnetBuildError, match="lack a round journal"):
        coverage_failure.recover_round(tmp_path)
    # Then: recovery rejects the residue without deleting the orphan
    assert log.read_bytes() == b"orphan fixture"


def test_should_reject_nested_symlink_when_coverage_root_escapes_workspace(
    tmp_path: Path,
) -> None:
    # Given: a coverage root symlink that escapes to an external directory
    outside = tmp_path / "outside"
    outside.mkdir()
    coverage_root = tmp_path / "build/coverage"
    coverage_root.parent.mkdir()
    coverage_root.symlink_to(outside, target_is_directory=True)
    # When: failed-round recovery inspects the unsafe ancestor
    with pytest.raises(
        coverage_dotnet_build.DotnetBuildError, match=r"unsafe \.NET coverage ancestor"
    ):
        # Then: recovery rejects the escape without touching the external target
        coverage_failure.recover_round(tmp_path)
    assert tuple(outside.iterdir()) == ()


def test_should_reject_symlink_when_existing_quarantine_contains_one(tmp_path: Path) -> None:
    # Given: an existing quarantine attempt whose retained log is a symlink
    _write_round_artifacts(tmp_path)
    attempt = coverage_failure.quarantine_round(
        tmp_path, _INPUT_SHA256, {"build": 0, "restore": 0, "test": 7}
    )
    retained = attempt / "dotnet-build.stdout"
    outside = tmp_path / "outside"
    retained.rename(outside)
    retained.symlink_to(outside)
    # When: incomplete quarantine recovery inspects the unsafe entry
    with pytest.raises(coverage_dotnet_build.DotnetBuildError, match="entry is unsafe"):
        # Then: recovery rejects the symlinked retained artifact
        coverage_failure.recover_incomplete(tmp_path)


def test_should_quarantine_canonical_log_when_subprocess_launch_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an execution whose subprocess launch writes a log and then fails
    install_decision(tmp_path)
    monkeypatch.setattr(
        coverage_observations,
        "current_reuse_context",
        lambda _root, **_kwargs: {
            key: "a" * (40 if key.startswith("source_") else 64)
            for key in coverage_observations._REUSE_CONTEXT_FIELDS
        },
    )
    log = tmp_path / coverage_dotnet_build.BUILD_ROOT / "dotnet-restore.stdout"
    state = coverage_execution._RunState(
        tmp_path,
        coverage_execution.default_coverage_paths(tmp_path),
        {},
        True,
        dotnet_host=coverage_environment.DotnetHost(Path("/trusted/dotnet"), 1, "b" * 64),
        prebuild_sha256=_INPUT_SHA256,
    )
    commands = _dotnet_commands()
    monkeypatch.setattr(coverage_execution, "_prepare_run", lambda _root: (state, commands))
    monkeypatch.setattr(
        coverage_environment,
        "runtime_attestation",
        lambda *_args: dict(coverage_dotnet_build.RUNTIME_ATTESTATION_FIXTURE),
    )

    def failed_launch(*_args: object, **_kwargs: object) -> int:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_bytes(b"launch fixture")
        raise FileNotFoundError("fixture")

    monkeypatch.setattr(coverage_dotnet_build, "capture_command", failed_launch)
    # When: the coverage execution attempts the failed launch
    with pytest.raises(FileNotFoundError, match="fixture"):
        coverage_execution.run_execute(tmp_path)
    # Then: the launch log is moved into one quarantine attempt
    attempts = tuple((tmp_path / coverage_dotnet_build.BUILD_ROOT / "failed").glob("*/attempt-*"))
    assert len(attempts) == 1
    assert (attempts[0] / log.name).read_bytes() == b"launch fixture"
    assert not log.exists()


@pytest.mark.usefixtures("staged_fixture_git")
def test_should_quarantine_all_created_raws_when_independent_collection_outlives_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A bound fixture round with a failing .NET test and independent Rust collection.
    install_decision(tmp_path)
    state = coverage_execution._RunState(
        tmp_path,
        coverage_execution.default_coverage_paths(tmp_path),
        {},
        True,
        bound=(_INPUT_SHA256, {}),
        prebuild_sha256=_INPUT_SHA256,
        rust_active=True,
    )
    commands = (*_dotnet_commands(), _command("rust_llvm_cov_json"), _command("coverage_verify"))
    monkeypatch.setattr(coverage_execution, "_prepare_run", lambda _root: (state, commands))
    monkeypatch.setattr(coverage_execution, "_complete_build", lambda _state: None)
    monkeypatch.setattr(coverage_dotnet_build, "restore_snapshot", lambda *_args: ())
    monkeypatch.setattr(coverage_dotnet, "verify_coverlet_toolchain", lambda *_args: "fixture")
    monkeypatch.setattr(
        coverage_observations,
        "current_reuse_context",
        lambda _root, **_kwargs: {
            name: "a" * (40 if name.startswith("source_") else 64)
            for name in coverage_observations._REUSE_CONTEXT_FIELDS
        },
    )

    def initialize(current: coverage_execution._RunState, _rows: object) -> None:
        coverage_failure.begin_round(tmp_path, _INPUT_SHA256, commands)
        current.journal_started = True

    def launch(_current: object, command: Mapping[str, object]) -> tuple[tuple[str, ...], int]:
        if command["id"] in {
            "dotnet_restore_locked",
            "dotnet_build_release",
            "dotnet_coverlet_data_types_json",
            "dotnet_coverlet_educational_json",
            "dotnet_coverlet_optimized_json",
            "dotnet_coverlet_random_number_generation_json",
        }:
            return ("fixture",), 0
        if command["id"] == "dotnet_coverlet_tensorpack_json":
            _write_round_artifacts(tmp_path)
            return ("fixture",), 7
        raw = tmp_path / coverage_rust.RUST_RAW_PATH
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(b"independent Rust raw fixture")
        return ("fixture",), 0

    monkeypatch.setattr(coverage_execution, "_initialize_dotnet_round", initialize)
    monkeypatch.setattr(coverage_execution, "_launch_command", launch)
    monkeypatch.setattr(dotnet_stamp, "before_coverage_build", lambda *_args: ({}, ()))
    # When: The collector finishes Rust, refuses publication and quarantines the failed round.
    with pytest.raises(
        coverage_gate.CoverageError,
        match="COV001_COMMAND_FAILED: dotnet_coverlet_tensorpack_json",
    ):
        coverage_execution.run_execute(tmp_path)
    attempts = tuple((tmp_path / coverage_dotnet_build.BUILD_ROOT / "failed").glob("*/attempt-*"))
    receipt = json.loads((tmp_path / "build/coverage/runner-observations.json").read_bytes())
    # Then: Both failed and successful diagnostic raws survive; none becomes accepted evidence.
    assert len(attempts) == 1
    assert (attempts[0] / "coverlet.json").read_bytes() == b'{"fixture":true}'
    orphan = (
        tmp_path / "build/coverage/rust/failed/orphans" / attempts[0].parent.name / attempts[0].name
    )
    assert (orphan / "llvm-cov.json").read_bytes() == b"independent Rust raw fixture"
    assert not (tmp_path / coverage_artifacts.DOTNET_RAW_PATH).exists()
    assert not (tmp_path / coverage_rust.RUST_RAW_PATH).exists()
    assert receipt["status"] == "failed"
    assert receipt["commands"][7] == {
        "argv": ["fixture"],
        "id": "rust_llvm_cov_json",
        "observed_exit": 0,
    }
    assert receipt["commands"][8]["status"] == "unavailable"
