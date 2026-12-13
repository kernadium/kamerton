"""Integrity is a real consumed unit, including changed tests/checkers and census/build inputs."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality import cli
from kamerton_quality.checker_controls import checker_mutations, checker_registry
from kamerton_quality.coverage_core import coverage_gate
from kamerton_quality.coverage_dotnet import coverage_dotnet_build
from kamerton_quality.coverage_evidence import coverage_part_replay
from kamerton_quality.coverage_evidence import coverage_raw_reuse as reuse
from kamerton_quality.coverage_execution import coverage_execution_parallel as execution
from kamerton_quality.gate_registry import QualityComponent, SourceBudgets
from kamerton_quality.language_verification import refactoring

from tools.quality.tests.coverage_evidence.test_coverage_part_raw_authentication import _RUNTIME
from tools.quality.tests.native_toolchains.fixture_host_support import (
    fixture_executable,
    stage_fixture_git,
)
from tools.quality.tests.source_organization.source_budget_test_support import git_comparison_base

_READS = (
    "tools/quality/tests/test_control.py",
    "tools/quality/src/kamerton_quality/checker_controls/checker_registry.py",
    "tools/quality/src/kamerton_quality/coverage_core/coverage_mutations.py",
    "tools/quality/fixtures/control.json",
    "spec/checker-registry.json",
    "spec/quality-gates.json",
    "spec/decisions/COV-001.json",
    "spec/source-ownership.json",
    "src/cpp/contracts/tests/control.cpp",
    "src/julia/Kamerton/test/control.jl",
    "src/rust/contracts/src/lib.rs",
    "src/dotnet/Contracts/packages.lock.json",
    "Makefile",
)


def test_should_retain_all_mutations_when_development_has_no_historical_controls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: A tiny authored mutation observation with its own real clean Git identity.
    # The development coverage registry is committed with every unit enforced: the mutation
    # sweep refuses to run while any unit is suspended for refactoring.
    registry = tmp_path / refactoring.POLICY_PATH
    registry.parent.mkdir()
    registry.write_text(
        json.dumps(
            {
                "schema": "kamerton.development-verification/v1",
                "coverage": dict.fromkeys(sorted(refactoring.UNITS), refactoring.ENFORCED),
            }
        )
    )
    baseline = git_comparison_base(tmp_path)
    expected = checker_registry._CHECKER_CONTROLS
    monkeypatch.setattr(
        checker_registry,
        "load_checker_registry",
        lambda _path: {"fixture": frozenset({"PLANTED_MUTATION"})},
    )
    monkeypatch.setattr(
        checker_registry,
        "_run_clean_controls",
        lambda _root, _temporary, _development: tuple(expected.values()),
    )
    observation = {"observed_exit": 1, "stderr": "PLANTED_MUTATION\n"}
    monkeypatch.setattr(checker_mutations, "run_mutation_subprocess", lambda *_args: observation)
    monkeypatch.setattr(checker_mutations, "cleanup_mutation_fixtures", lambda _root: None)
    # When: The real mutation runner emits its development-scoped receipt.
    output = tmp_path / "mutation-development.json"
    receipt = checker_registry.run_mutations(tmp_path, output, True, development=True)
    # Then: Every current control and mutation remains required without historical coverage claims.
    assert receipt["executed_mutation_ids"] == ["PLANTED_MUTATION"]
    assert receipt["source_commit"] == baseline and receipt["source_dirty"] is False
    assert receipt["mutations"] == {"PLANTED_MUTATION": observation}
    assert set(cast(list[str], receipt["executed_control_ids"])) == set(expected.values())
    assert "full_mode_only_controls" not in receipt
    assert "coverage_input_sha256" not in receipt


def test_should_count_current_controls_when_development_clean_controls_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: Expensive clean-control bodies isolated at their existing execution seams.
    monkeypatch.setattr(checker_mutations, "run_builtin_controls", lambda *_args: None)
    monkeypatch.setattr(
        checker_registry, "require_clean_test_contract_controls", lambda _path: None
    )
    monkeypatch.setattr(checker_registry, "_julia_test_contract_active", lambda _root: False)
    monkeypatch.setattr(checker_registry, "_smoke_rule", lambda *_args: "CONTROL")
    observed: list[bool] = []
    monkeypatch.setattr(
        checker_registry,
        "_run_registered_controls",
        lambda _root, development: observed.append(development),
    )
    # When: The existing clean-control runner returns the executed-control inventory.
    controls = checker_registry._run_clean_controls(tmp_path, tmp_path, True)
    # Then: every current control is counted exactly once, without a full-only branch.
    assert observed == [True]
    assert set(controls) == set(checker_registry._CHECKER_CONTROLS.values())


@pytest.mark.parametrize(
    "command", ("check-tests", "mutate-checkers"), ids=("integrity", "mutations")
)
def test_should_parse_explicit_scope_when_development_integrity_is_requested(command: str) -> None:
    # Given: Each existing integrity command, with its normal output argument.
    argv = [command, "--require-complete", "--output", "build/quality/development.json"]
    # When: The registered CLI parses default/full and explicit development requests.
    full = cli.build_parser().parse_args(argv)
    development = cli.build_parser().parse_args([*argv, "--development"])
    # Then: Default behavior is unchanged; only an explicit flag changes integrity scope.
    assert not full.development and development.development
    assert full.handler is development.handler is cli._run_integrity


def _source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for relative in (*_READS, ".gitignore"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("build/\n" if relative == ".gitignore" else "original input\n")
    for arguments in (
        ("init", "-q"),
        ("add", "."),
        (
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ),
    ):
        subprocess.run(
            (str(fixture_executable()), *arguments), cwd=tmp_path, check=True, capture_output=True
        )
        if arguments[0] == "init":
            stage_fixture_git(tmp_path)
    components = tuple(
        QualityComponent(
            name, "interpreted", Path(path), {"test": (("test",),)}, SourceBudgets(450, 80, 300, 10)
        )
        for name, path in (
            ("quality_tools", "tools/quality"),
            ("rust_burn", "src/rust"),
            ("dotnet_educational", "src/dotnet"),
        )
    )
    monkeypatch.setattr(
        coverage_part_replay, "validate_quality_registry", lambda *_args: components
    )
    monkeypatch.setattr(coverage_part_replay, "_source_proof", lambda _part: _RUNTIME)
    monkeypatch.setattr(
        coverage_gate,
        "coverage_input",
        lambda *_args, **_kwargs: ("", {"actual_census": "bound"}, (), ()),
    )
    artifact = tmp_path / "build/coverage/dotnet/bin/control.dll"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"actual built fixture bytes")
    monkeypatch.setattr(
        coverage_dotnet_build,
        "consumed_identities",
        lambda *_args, **_kwargs: (
            {
                "path": artifact.relative_to(tmp_path).as_posix(),
                "byte_count": artifact.stat().st_size,
                "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            },
        ),
    )
    return tmp_path


def _part(root: Path, inputs: dict[str, str]) -> reuse.CoveragePart:
    projection = {"status": "passed"}
    return reuse.CoveragePart(
        "integrity",
        {
            "attempt_id": "original",
            "source_commit": "a" * 40,
            "source_tree": "b" * 40,
            "repository_root": root.as_posix(),
        },
        inputs,
        ({"id": "integrity_check_tests", "argv": ["check"], "observed_exit": 0},),
        {},
        projection,
        hashlib.sha256(coverage_gate.canonical_json_bytes(projection)).hexdigest(),
        ("integrity_check_tests",),
        {},
    )


@pytest.mark.parametrize(
    "relative",
    [
        pytest.param("tools/quality/tests/test_control.py", id="test"),
        pytest.param(
            "tools/quality/src/kamerton_quality/checker_controls/checker_registry.py", id="checker"
        ),
        pytest.param(
            "tools/quality/src/kamerton_quality/coverage_core/coverage_mutations.py", id="mutation"
        ),
        pytest.param("tools/quality/fixtures/control.json", id="fixture"),
        pytest.param("spec/checker-registry.json", id="checker-registry"),
        pytest.param("spec/quality-gates.json", id="quality-registry"),
        pytest.param("spec/decisions/COV-001.json", id="coverage-decision"),
        pytest.param("spec/source-ownership.json", id="ownership"),
        pytest.param("src/cpp/contracts/tests/control.cpp", id="cpp"),
        pytest.param("src/julia/Kamerton/test/control.jl", id="julia"),
        pytest.param("src/rust/contracts/src/lib.rs", id="rust"),
        pytest.param("src/dotnet/Contracts/packages.lock.json", id="dotnet-lock"),
        pytest.param("Makefile", id="makefile"),
        pytest.param("untracked/checker-fixture.json", id="untracked-fixture"),
        pytest.param("build/coverage/dotnet/bin/control.dll", id="build-binary"),
    ],
)
def test_should_rerun_integrity_when_any_consumed_test_checker_or_census_input_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relative: str
) -> None:
    # Given: A real tracked/untracked read set and actual consumed build bytes in the closure.
    root = _source(tmp_path, monkeypatch)
    part = _part(root, {})
    before = dict(coverage_part_replay.part_inputs(part, root))
    # When: A checked test/source, checker/fixture/registry/lock or actual build artifact changes.
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("changed consumed input\n")
    after = dict(coverage_part_replay.part_inputs(part, root))
    # Then: The real selector refuses the old integrity vector and retains its refusal reason.
    chosen = reuse.select_reusable_parts((_part(root, before),), {"integrity": after}, root=root)
    assert before != after and chosen.run == {"integrity"} and not chosen.kept
    assert "input or source attempt differs" in chosen.refusals["integrity"]


def test_should_rerun_integrity_when_its_actual_prebuild_census_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: An unchanged source set and a captured complete prebuild census identity.
    root = _source(tmp_path, monkeypatch)
    part = _part(root, {})
    before = dict(coverage_part_replay.part_inputs(part, root))
    # When: A census-consumed input changes independently of registered source bytes.
    monkeypatch.setattr(
        coverage_gate,
        "coverage_input",
        lambda *_args, **_kwargs: ("", {"actual_census": "changed"}, (), ()),
    )
    after = dict(coverage_part_replay.part_inputs(part, root))
    # Then: The original integrity cannot carry, even while its original registry is unchanged.
    assert before["coverage_prebuild_census"] != after["coverage_prebuild_census"]


def test_should_keep_fresh_dotnet_build_dependency_when_changed_integrity_is_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Old .NET collector evidence, but changed tests/checkers require a new integrity unit.
    names = (
        "dotnet_restore_locked",
        "dotnet_build_release",
        "integrity_check_tests",
        "integrity_mutate_checkers",
        "coverage_census",
        "dotnet_coverlet_tensorpack_json",
        "rust_llvm_cov_json",
    )
    commands = tuple({"id": name, "argv": [name], "expected_exit": 0} for name in names)
    old = _part(tmp_path, {})
    old = replace(
        old,
        part_id="dotnet",
        commands=tuple({**row, "observed_exit": 0} for row in (*commands[:2], commands[-2])),
    )
    monkeypatch.setattr(execution, "validate_part", lambda *_args, **_kwargs: {})
    # When: The existing dependency graph closes the actual selected integrity and Rust commands.
    selected = execution.select_part_commands(
        commands,
        frozenset((*names[2:5], names[-1])),
        ((old, {}),),
        dotnet_active=True,
        root=tmp_path,
    )
    # Then: Actual restore/build still run; unchanged .NET coverage tests are not recollected.
    assert [row["id"] for row in selected] == [*names[:5], names[-1]]
