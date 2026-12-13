"""Current folded development policy, source custody and release-reuse boundaries."""

from __future__ import annotations

import json
import os
import subprocess
from contextlib import nullcontext
from pathlib import Path
from typing import NoReturn

import pytest
import rfc8785
from kamerton_quality.coverage_evidence import coverage_part_replay
from kamerton_quality.coverage_evidence import coverage_parts_annex as policy
from kamerton_quality.coverage_evidence.coverage_raw_bindings import CoverageArtifactError
from kamerton_quality.coverage_execution import coverage_execution, coverage_outer
from kamerton_quality.coverage_rust import coverage_rust_environment

from tools.quality.tests.native_toolchains.fixture_host_support import (
    fixture_executable,
    stage_fixture_git,
)

_SOURCE = Path(__file__).resolve().parents[4]
_DECISION = "spec/decisions/COV-001.json"
_STANDALONE_ANNEX = "spec/coverage-parts-annex.json"


@pytest.fixture
def current_policy(tmp_path: Path) -> Path:
    target = tmp_path / _DECISION
    target.parent.mkdir(parents=True)
    target.write_bytes((_SOURCE / _DECISION).read_bytes())
    return tmp_path


def test_should_read_current_folded_policy_when_no_annex_or_approval_copy_exists(
    current_policy: Path,
) -> None:
    # Given: actual current COV policy without a separate optional tooling artifact.
    decision = json.loads((current_policy / _DECISION).read_bytes())
    # When: part admission reads its selected folded development declaration.
    document = policy.load_parts_annex(current_policy)
    coverage_part_replay.require_part_policy(current_policy)
    # Then: its closed declarations come from current COV and never authorize release reuse.
    assert document["part_reuse"] == decision["execution"]["part_reuse"]
    assert document["part_projection_report"] == decision["evidence"]["part_projection_report"]
    actual_source = decision["execution"]["environment"]["rust_coverage_child"][
        "authenticated_local_values"
    ]
    assert document["rust_source_environment"] == {
        name: actual_source[name] for name in ("KAMERTON_SOURCE_COMMIT", "KAMERTON_SOURCE_TREE")
    }
    reuse = document["part_reuse"]
    assert isinstance(reuse, dict)
    assert reuse["scope"] == "development"
    assert reuse["release_reuses_parts"] is False
    assert not (current_policy / _STANDALONE_ANNEX).exists()


@pytest.mark.parametrize(
    "fault",
    (
        "missing",
        "predecessor",
        "missing-reuse",
        "release",
        "source-missing",
        "unknown-reuse",
        "symlink",
    ),
    ids=(
        "missing",
        "predecessor",
        "missing-reuse",
        "release",
        "source-missing",
        "unknown-reuse",
        "symlink",
    ),
)
def test_should_refuse_part_admission_when_current_folded_policy_is_missing_or_malformed(
    current_policy: Path, fault: str
) -> None:
    # Given: one selected current policy requirement is absent or malformed.
    path = current_policy / _DECISION
    document = json.loads(path.read_bytes())
    if fault == "missing":
        path.unlink()
    elif fault == "predecessor":
        document["revision"] = 40
    elif fault == "missing-reuse":
        del document["execution"]["part_reuse"]
    elif fault == "release":
        document["execution"]["part_reuse"]["release_reuses_parts"] = True
    elif fault == "source-missing":
        del document["execution"]["environment"]["rust_coverage_child"][
            "authenticated_local_values"
        ]["KAMERTON_SOURCE_TREE"]
    elif fault == "unknown-reuse":
        document["execution"]["part_reuse"]["unknown"] = True
    if fault != "missing":
        path.write_bytes(rfc8785.dumps(document))
    if fault == "symlink":
        target = path.with_suffix(".copy")
        path.rename(target)
        path.symlink_to(target)
    # When: unselected annex bytes exist beside the defective selected current declaration.
    annex_file = current_policy / _STANDALONE_ANNEX
    annex_file.parent.mkdir(parents=True, exist_ok=True)
    annex_file.write_bytes(b"standalone annex is not an authorization source")
    # Then: no standalone annex file can rescue that declaration or permit release reuse.
    with pytest.raises(CoverageArtifactError):
        coverage_part_replay.require_part_policy(current_policy)


def test_should_refuse_full_execution_before_locks_when_current_policy_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: no current policy and a lock boundary that must never be reached.
    def forbidden(*_args: object) -> NoReturn:
        pytest.fail("full execution reached preparation without current folded policy")

    monkeypatch.setattr(coverage_outer, "outer_run_lock", forbidden)
    # When: the real full execution entry performs its ordinary policy preflight.
    # Then: it fails before locks, preparation or any native child.
    with pytest.raises(CoverageArtifactError, match="Current coverage policy is missing"):
        coverage_execution.run_execute(tmp_path)


def test_should_preserve_fresh_full_entry_when_folded_parts_remain_development_only(
    current_policy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: current folded policy and an inert normal full-run executor.
    monkeypatch.setattr(coverage_outer, "outer_run_lock", lambda _root: nullcontext())
    monkeypatch.setattr(coverage_execution, "_run_execute_locked", lambda _root: 0)
    # When: full execution enters its existing fresh path.
    result = coverage_execution.run_execute(current_policy)
    # Then: ordinary delegation works without allowing part reuse in release evidence.
    assert result == 0
    reuse = policy.load_parts_annex(current_policy)["part_reuse"]
    assert isinstance(reuse, dict)
    assert reuse["release_reuses_parts"] is False


def test_should_refuse_rust_source_values_before_host_or_identity_when_current_policy_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: no selected current policy and source capture forbidden before admission.
    def forbidden(*_args: object) -> NoReturn:
        pytest.fail("Rust source capture ran without current folded policy")

    monkeypatch.setattr(coverage_rust_environment, "source_environment", forbidden)
    # When: the real empty-base Rust environment enters declaration admission.
    # Then: neither ambient values nor a standalone annex can authorize source injection.
    with pytest.raises(CoverageArtifactError, match="Current coverage policy is missing"):
        coverage_rust_environment.build_closed_environment(
            tmp_path,
            tmp_path,
            tmp_path,
            {},
            coverage_rust_environment.RustCargoHost(
                tmp_path, tmp_path, tmp_path, tmp_path, tmp_path
            ),
        )


def test_should_supply_authenticated_git_identity_when_current_folded_policy_is_selected(
    current_policy: Path,
    tmp_path: Path,
) -> None:
    # Given: A real clean Git fixture, current folded policy and inert host executables.
    runner_bin = tmp_path / "host-bin"
    runner_bin.mkdir()
    for name in ("rustup", "native-cc", "native-ld"):
        path = runner_bin / name
        path.write_text("fixture executable\n")
        path.chmod(0o755)
    for name, target in (("cargo", "rustup"), ("cc", "native-cc"), ("ld", "native-ld")):
        (runner_bin / name).symlink_to(runner_bin / target)
    for relative in ("cargo-home", "rustup-home"):
        (current_policy / relative).mkdir()

    def git(*arguments: str) -> str:
        return subprocess.run(
            (str(fixture_executable()), "--no-optional-locks", *arguments),
            cwd=current_policy,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()

    (current_policy / ".gitignore").write_text("build/\n")
    git("init", "--quiet")
    stage_fixture_git(current_policy)
    git("add", ".")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-qm",
        "fixture",
    )
    runner = {
        "PATH": runner_bin.as_posix() + os.pathsep + str(fixture_executable().parent),
        "CARGO_HOME": (current_policy / "cargo-home").as_posix(),
        "RUSTUP_HOME": (current_policy / "rustup-home").as_posix(),
    }
    # When: Real empty-base construction authenticates declaration and current Git identity.
    child = coverage_rust_environment.activate_rust_environment(
        current_policy, runner, current_policy / "cargo-home", current_policy / "rustup-home"
    ).child
    # Then: Values are derived, never copied from arbitrary ambient identity claims.
    assert child["KAMERTON_SOURCE_COMMIT"] == git("rev-parse", "HEAD")
    assert child["KAMERTON_SOURCE_TREE"] == git("rev-parse", "HEAD^{tree}")
    runner["KAMERTON_SOURCE_TREE"] = "a" * 40
    with pytest.raises(CoverageArtifactError, match="caller source identity differs"):
        coverage_rust_environment.activate_rust_environment(
            current_policy, runner, current_policy / "cargo-home", current_policy / "rustup-home"
        )
