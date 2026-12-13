"""Environment-boundary tests for the closed coverage runner."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.checker_controls import checker_controls
from kamerton_quality.coverage_core import coverage_architecture, coverage_artifacts
from kamerton_quality.coverage_core import coverage_gate as gate
from kamerton_quality.coverage_core.coverage_gate import canonical_json_bytes
from kamerton_quality.coverage_dotnet import coverage_dotnet_build
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.coverage_execution import (
    coverage_environment,
    coverage_execution,
    coverage_execution_commands,
)
from kamerton_quality.coverage_rust import coverage_rust_environment, coverage_rust_input
from kamerton_quality.gate_registry import RegistryError


@pytest.mark.parametrize(
    "staged",
    [pytest.param(True, id="staged-git"), pytest.param(False, id="missing-locator")],
)
def test_should_bind_integrity_source_when_git_path_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prepared_git_lookup: Path, staged: bool
) -> None:
    # Given: a real temporary Git repository and a closed PATH, with or without its locator.
    subprocess.run([str(prepared_git_lookup), "init", "--quiet", str(tmp_path)], check=True)
    subprocess.run(
        [
            str(prepared_git_lookup),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "--allow-empty",
            "--quiet",
            "-m",
            "fixture",
        ],
        cwd=tmp_path,
        check=True,
    )
    expected = subprocess.check_output(
        [str(prepared_git_lookup), "rev-parse", "HEAD"], cwd=tmp_path, text=True
    ).strip()
    if staged:
        receipt = tmp_path / "build/coverage/tmp/test-tools.json"
        receipt.parent.mkdir(parents=True)
        receipt.write_text(
            json.dumps(
                {
                    "git_executable": str(prepared_git_lookup),
                    "schema": "kamerton.coverage-test-tools/v1",
                }
            ),
            encoding="utf-8",
        )
    monkeypatch.setenv("PATH", "")
    # When: the shared integrity receipt fields resolve and query the actual Git host.
    if staged:
        fields = checker_controls.integrity_input_fields(tmp_path, development=False)
        # Then: source identity is real and the staged, untracked locator remains visible.
        assert fields["source_commit"] == expected
        assert fields["source_dirty"] is True
        assert fields["execution_scope"] == "full"
    else:
        # Missing custody refuses instead of falling back to an arbitrary executable.
        with pytest.raises(RegistryError, match="staged test tools locator is not a regular file"):
            checker_controls.integrity_input_fields(tmp_path, development=False)
    assert os.environ["PATH"] == ""


def test_should_use_the_runner_validation_seam_when_command_environments_are_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: callers replace the original runner's environment-validation binding
    commands = ({"id": "fixture", "environment_id": "fixture-child"},)
    observations: list[Mapping[str, object]] = []
    monkeypatch.setattr(coverage_execution, "require_runner_environment", observations.append)

    # When: the runner validates active commands through its extracted helper
    coverage_execution.require_runner_environments({}, commands, closed=False)

    # Then: validation still resolves the original runner binding once per command
    assert observations == list(commands)


def test_should_use_the_runner_launch_seam_when_a_cpp_command_is_dispatched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: callers replace the original runner's validation and C++ launch bindings
    state = coverage_execution._RunState(
        tmp_path, coverage_execution.default_coverage_paths(tmp_path), {}, False
    )
    command = {"id": "cpp_coverage_configure", "argv": ["fixture-cmake"]}
    observations: list[object] = []
    monkeypatch.setattr(
        coverage_execution,
        "require_runner_environment",
        lambda value: observations.append(("validation", value)),
    )

    def launch(
        current: coverage_execution._RunState, value: Mapping[str, object], argv: tuple[str, ...]
    ) -> tuple[tuple[str, ...], int]:
        observations.append(("launch", current, value, argv))
        return argv, 17

    monkeypatch.setattr(coverage_execution, "_launch_cpp_command", launch)

    # When: dispatch runs without an actual tool process or device context
    result = coverage_execution._launch_command(state, command)

    # Then: validation precedes the patched launch and the argv/exit result is unchanged
    assert result == (("fixture-cmake",), 17)
    assert observations == [
        ("validation", command),
        ("launch", state, command, ("fixture-cmake",)),
    ]


def _placeholder_rust_host() -> coverage_rust_environment.RustCargoHost:
    fixture = Path("/fixture")
    return coverage_rust_environment.RustCargoHost(fixture, fixture, fixture, fixture, fixture)


def _arrange_combined_activation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, str]:
    cargo_home = tmp_path / "cargo-home"
    rustup_home = tmp_path / "rustup-home"
    packages = tmp_path / "packages"
    for directory in (cargo_home, rustup_home, packages):
        directory.mkdir()
    activated = coverage_rust_environment.RustCoverageEnvironment(
        {
            "CARGO_HOME": cargo_home.as_posix(),
            "RUSTUP_HOME": rustup_home.as_posix(),
        },
        _placeholder_rust_host(),
    )
    dotnet_host = coverage_environment.DotnetHost(Path("/fixture/dotnet"), 1, "a" * 64)
    runner_path = (tmp_path / "runner-path").as_posix()
    monkeypatch.setenv("CARGO_HOME", cargo_home.as_posix())
    monkeypatch.setenv("PATH", runner_path)
    monkeypatch.setenv("RUSTUP_HOME", rustup_home.as_posix())
    monkeypatch.setenv("KAMERTON_LLVM_DATA_HOME", (tmp_path / "llvm-data").as_posix())
    monkeypatch.setattr(
        coverage_execution, "load_coverage_decision", lambda _paths: {"execution": {}}
    )
    monkeypatch.setattr(
        coverage_execution,
        "load_engine_ids",
        lambda _path: ("dotnet_educational", "dotnet_optimized"),
    )
    monkeypatch.setattr(
        coverage_rust_input,
        "load_component_ids",
        lambda *_args: ("rust_educational",),
    )
    monkeypatch.setattr(coverage_rust_input, "active_commands", lambda *_args: ())
    monkeypatch.setattr(
        coverage_rust_environment,
        "activate_rust_environment",
        lambda *_args, **_kwargs: activated,
    )
    monkeypatch.setattr(
        coverage_environment,
        "resolve_dotnet_host",
        lambda *_args: dotnet_host,
    )
    monkeypatch.setattr(coverage_environment, "reject_caller_overrides", lambda *_args: None)
    monkeypatch.setattr(
        coverage_environment,
        "activate_dotnet_environment",
        lambda *_args: coverage_environment.DotnetEnvironment(
            {"PATH": (tmp_path / "build/coverage/path").as_posix()},
            {},
            packages,
            dotnet_host,
        ),
    )
    monkeypatch.setattr(
        coverage_architecture,
        "resolve_architecture_binding",
        lambda *_args: coverage_architecture.ArchitectureBinding("a" * 64, (), "b" * 64),
    )
    monkeypatch.setattr(coverage_execution, "_stage_test_git_executable", lambda *_args: None)
    monkeypatch.setattr(coverage_dotnet_build, "stage_coverlet", lambda *_args: None)
    monkeypatch.setattr(
        coverage_execution,
        "coverage_input",
        lambda *_args, **_kwargs: ("c" * 64, {}, (), ()),
    )
    return cargo_home, rustup_home, runner_path


def test_should_stage_rust_runner_inputs_when_dotnet_and_rust_are_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: both registered .NET and quality-admitted Rust activate in one coverage run
    cargo_home, rustup_home, runner_path = _arrange_combined_activation(tmp_path, monkeypatch)

    # When: the combined outer runner prepares its closed command environments
    state, commands = coverage_execution._prepare_run(tmp_path)

    # Then: Rust runner inputs survive locally without widening the .NET child
    receipt = json.loads((tmp_path / "build/coverage/tmp/rust-mutation-runner.json").read_bytes())
    assert commands == ()
    assert state.dotnet_active and state.rust_active
    assert set(state.environment) == {"PATH"}
    assert receipt["environment"] == {
        "CARGO_HOME": cargo_home.as_posix(),
        "PATH": runner_path,
        "RUSTUP_HOME": rustup_home.as_posix(),
        "KAMERTON_LLVM_DATA_HOME": (tmp_path / "llvm-data").as_posix(),
    }


@pytest.mark.parametrize(
    "engine_id",
    ("dotnet_educational", "dotnet_optimized"),
    ids=("educational-only", "optimized-only"),
)
def test_should_refuse_command_selection_when_only_one_dotnet_engine_is_registered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine_id: str
) -> None:
    # Given: only one of the paired .NET entries is in the coverage registry.
    monkeypatch.setattr(coverage_execution, "load_coverage_decision", lambda _: {"execution": {}})
    monkeypatch.setattr(coverage_execution, "load_engine_ids", lambda _: (engine_id,))

    def forbid_command_selection(*_args: object, **_kwargs: object) -> None:
        pytest.fail("command selection started before .NET pair activation was checked")

    monkeypatch.setattr(coverage_execution_commands, "_active_commands", forbid_command_selection)
    # When: coverage prepares its command environment.
    # Then: the pair rule refuses the registry before any commands can be selected.
    with pytest.raises(gate.CoverageError, match="requires both dotnet") as refused:
        coverage_execution._prepare_environment(tmp_path)
    assert refused.value.rule_id == "COV001_DOTNET_COVERLET_SEQUENCE"
    assert isinstance(refused.value.__cause__, coverage_artifacts.DotnetCoverletSequenceError)


def test_should_stage_resolved_git_without_extending_closed_path_when_outer_path_contains_git(
    tmp_path: Path,
) -> None:
    # Given: Git is executable only through the outer runner's PATH
    git_host = tmp_path / "runner-bin/git"
    git_host.parent.mkdir()
    git_host.write_bytes(b"git host")
    git_host.chmod(0o700)

    # When: the runner supplies Git to measured generation-source tests
    coverage_execution._stage_test_git_executable(tmp_path, {"PATH": git_host.parent.as_posix()})

    # Then: a canonical absolute-path receipt is written without populating the closed PATH
    receipt_path = tmp_path / "build/coverage/tmp/test-tools.json"
    receipt = json.loads(receipt_path.read_bytes())
    assert receipt == {
        "git_executable": git_host.resolve().as_posix(),
        "schema": "kamerton.coverage-test-tools/v1",
    }
    assert receipt_path.read_bytes() == canonical_json_bytes(receipt)
    assert not (tmp_path / "build/coverage/path/git").exists()


@pytest.mark.parametrize("prepare", (False, True), ids=("comparison", "prepared-launch"))
@pytest.mark.parametrize("available", (False, True), ids=("missing-node", "parent-only-node"))
def test_should_resolve_only_parent_node_when_ordinary_child_path_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prepare: bool, available: bool
) -> None:
    # Given: The real closed environment policy, an empty child PATH and a parent-only Node locator.
    source = Path(__file__).resolve().parents[4] / "spec/decisions/COV-001.json"
    execution = cast(Mapping[str, object], json.loads(source.read_bytes())["execution"])
    closed = coverage_environment.closed_test_environment(tmp_path, execution, prepare=True)
    monkeypatch.setattr(
        coverage_observations, "_closed_test_environment", lambda *_args, **_kwargs: closed
    )
    staged: list[tuple[Path, Mapping[str, str], bool]] = []

    def stage_tools(
        root: Path, environment: Mapping[str, str], *, include_rust: bool = False
    ) -> None:
        staged.append((root, dict(environment), include_rust))

    monkeypatch.setattr(coverage_environment, "stage_test_git_executable", stage_tools)
    runner_bin = tmp_path / "runner-bin"
    runner_bin.mkdir()
    node = runner_bin / "node"
    if available:
        node.write_bytes(b"test-only executable locator; never launched")
        node.chmod(0o700)
    monkeypatch.setenv("PATH", runner_bin.as_posix())
    monkeypatch.setenv("NODE_OPTIONS", "--require=/test-only-parent-injection.cjs")
    command = (
        "node",
        "--test",
        "tools/quality/tests/docs_site/interactions/search.test.mjs",
        "tools/quality/tests/docs_site/labs/lab-models.test.mjs",
    )
    # When: Ordinary command preparation resolves its logical Node host, without executing it.
    if available:
        argv, child = coverage_observations.ordinary_test_command(
            tmp_path, command, coverage=False, prepare=prepare
        )
        # Then: Only argv[0] changes; actual flags/paths and the closed environment stay exact.
        assert argv == (node.resolve().as_posix(), *command[1:])
        assert child == closed
        assert "NODE_OPTIONS" not in child
    else:
        with pytest.raises(FileNotFoundError, match="node is absent from runner PATH"):
            coverage_observations.ordinary_test_command(
                tmp_path, command, coverage=False, prepare=prepare
            )
        # Missing parent custody cannot fall back to an ambient or staged .NET executable.
        assert not node.exists()
    assert closed["PATH"] != os.environ["PATH"]
    assert list(Path(closed["PATH"]).iterdir()) == []
    assert len(staged) == int(prepare)
    if prepare:
        assert staged[0] == (tmp_path, dict(os.environ), True)


def _fresh_python_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, triton: bool = False
) -> tuple[Path, tuple[str, ...]]:
    source = Path(__file__).resolve().parents[4]
    root = tmp_path / "standalone"
    root.mkdir()
    # Reuse the running test environment's complete prefix, not a bare base-interpreter link.
    (root / ".venv").symlink_to(Path(sys.prefix), target_is_directory=True)
    execution = cast(
        Mapping[str, object],
        json.loads((source / "spec/decisions/COV-001.json").read_bytes())["execution"],
    )
    monkeypatch.setattr(
        coverage_observations,
        "_closed_test_environment",
        lambda repository, prepare=False: coverage_environment.closed_test_environment(
            repository, execution, prepare=prepare
        ),
    )
    files: tuple[str, ...]
    if triton:
        files = (
            "src/python/triton/tests/runtime/session_environment_test_support.py",
            "spec/decisions/COV-001.json",
        )
    else:
        files = (
            "canonical-reference/src/kamerton_canonical/__init__.py",
            "canonical-reference/src/kamerton_canonical/runner/__init__.py",
            "canonical-reference/src/kamerton_canonical/runner/suite/__init__.py",
            "canonical-reference/src/kamerton_canonical/runner/suite/generation_source.py",
            "canonical-reference/tests/suite/test_generation_source.py",
        )
    for relative in files:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, target)
    command = (
        "env",
        "PYTHONPATH=canonical-reference/src:canonical-reference:"
        f"{source / 'tools/quality/src'}:{source / 'tools/test-harness/src'}",
        ".venv/bin/python",
    )
    return root, command


def _run_unprepared_command(
    root: Path, command: tuple[str, ...], *, timeout: int
) -> tuple[Path, Mapping[str, str], subprocess.CompletedProcess[bytes]]:
    receipt = root / "build/coverage/tmp/test-tools.json"
    assert not receipt.exists()
    argv, unprepared = coverage_observations.ordinary_test_command(root, command, coverage=False)
    # Create only the preexisting closed roots, not any test-tools or build receipt.
    Path(unprepared["TMPDIR"]).mkdir(parents=True)
    Path(unprepared["PATH"]).mkdir()
    before = subprocess.run(
        argv, cwd=root, env=unprepared, capture_output=True, timeout=timeout, check=False
    )
    return receipt, unprepared, before


def test_should_run_real_canonical_git_cases_when_standalone_quality_has_no_prior_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prepared_git_lookup: Path
) -> None:
    # Given: copied exact canonical source/tests, outside the checkout, with no coverage output.
    root, prefix = _fresh_python_child(tmp_path, monkeypatch)
    command = (
        *prefix,
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        "-W",
        "error",
        "-ra",
        "-o",
        "python_classes=Test* When*",
        "-o",
        "python_functions=test_* should_*",
        "canonical-reference/tests/suite/test_generation_source.py",
    )
    receipt, unprepared, before = _run_unprepared_command(root, command, timeout=30)

    # When: the normal executor's existing preparation seam supplies its own resolved Git host.
    argv, child = coverage_observations.ordinary_test_command(
        root, command, coverage=False, prepare=True
    )
    after = subprocess.run(argv, cwd=root, env=child, capture_output=True, timeout=30, check=False)

    # Then: the discriminating baseline fails, all real Git cases pass, and PATH stays empty.
    assert before.returncode != 0 and b"9 errors" in before.stdout
    assert after.returncode == 0, after.stdout + after.stderr
    assert b"16 passed" in after.stdout
    assert child["PATH"] == unprepared["PATH"]
    assert list(Path(child["PATH"]).iterdir()) == []
    assert json.loads(receipt.read_bytes())["git_executable"] == prepared_git_lookup.as_posix()
    assert not (root / "build/coverage/results").exists()


def test_should_supply_triton_session_git_when_standalone_quality_has_no_prior_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prepared_git_lookup: Path
) -> None:
    # Given: the exact python_triton session helper in a fresh outside-checkout closed child.
    root, prefix = _fresh_python_child(tmp_path, monkeypatch, triton=True)
    script = """
import os, pathlib, runpy, shutil, subprocess
support = runpy.run_path('src/python/triton/tests/runtime/session_environment_test_support.py')
prepared = support['prepare_session_environment'](os.environ, pathlib.Path.cwd())
try:
    directory = prepared.git_directory
    assert directory is not None, 'standalone Git locator was not prepared'
    assert sorted(path.name for path in directory.iterdir()) == ['git']
    git = shutil.which('git')
    assert git == str(directory / 'git')
    subprocess.run([git, '--version'], check=True, timeout=5)
finally:
    prepared.release()
    if prepared.git_directory is not None:
        assert not prepared.git_directory.exists()
"""
    command = (
        "env",
        "TRITON_CACHE_DIR=build/coverage/python_triton/triton-cache",
        *prefix[1:],
        "-c",
        script,
    )
    receipt, unprepared, before = _run_unprepared_command(root, command, timeout=15)

    # When: standalone normal preparation stages the same locator and a fresh Triton cache.
    argv, child = coverage_observations.ordinary_test_command(
        root, command, coverage=False, prepare=True
    )
    after = subprocess.run(argv, cwd=root, env=child, capture_output=True, timeout=15, check=False)

    # Then: the real session needs no prior coverage, admits only Git, and cleans its private link.
    assert before.returncode != 0 and b"standalone Git locator was not prepared" in before.stderr
    assert after.returncode == 0, after.stdout + after.stderr
    assert b"git version" in after.stdout
    assert receipt.is_file()
    assert json.loads(receipt.read_bytes())["git_executable"] == prepared_git_lookup.as_posix()
    assert child["PATH"] == unprepared["PATH"]
    assert list(Path(child["PATH"]).iterdir()) == []
    assert not (root / "build/coverage/results").exists()


@pytest.mark.parametrize("unsafe", ("symlink", "directory"), ids=("symlink", "directory"))
def test_should_refuse_unsafe_locator_when_standalone_test_tools_are_prepared(
    tmp_path: Path, unsafe: str
) -> None:
    # Given: a real parent Git host but a non-regular destination in the private locator root.
    receipt = tmp_path / "build/coverage/tmp/test-tools.json"
    receipt.parent.mkdir(parents=True)
    if unsafe == "symlink":
        target = tmp_path / "target"
        target.write_bytes(b"untouched")
        receipt.symlink_to(target)
    else:
        receipt.mkdir()

    # When: preparation tries to supply the exact parent tool without opening PATH.
    with pytest.raises(coverage_dotnet_build.DotnetBuildError, match="unsafe stale build path"):
        coverage_environment.stage_test_git_executable(tmp_path, {"PATH": "/usr/bin:/bin"})

    # Then: unsafe state is retained rather than followed or silently overwritten.
    assert receipt.is_symlink() if unsafe == "symlink" else receipt.is_dir()


def test_should_refuse_missing_git_when_standalone_test_tools_are_prepared(tmp_path: Path) -> None:
    # Given: no Git host on the explicitly supplied parent PATH and no prior locator.
    receipt = tmp_path / "build/coverage/tmp/test-tools.json"

    # When: preparation attempts to resolve the required tool.
    with pytest.raises(FileNotFoundError, match="git is absent from runner PATH"):
        coverage_environment.stage_test_git_executable(tmp_path, {"PATH": ""})

    # Then: no success locator is fabricated for the missing host.
    assert not receipt.exists()


def test_should_ignore_python_symlink_when_it_is_declared_run_residue(tmp_path: Path) -> None:
    # Given: a pytest-created Python symlink beneath the declared build-residue root
    target = tmp_path / "target.txt"
    target.write_text("value", encoding="utf-8")
    residue = tmp_path / "build/coverage/tmp/pytest-of-root/rogue.py"
    residue.parent.mkdir(parents=True)
    residue.symlink_to(target)

    # When: repository Python files are classified during the same coverage run
    gate._classify_repository_python(tmp_path, (), ("build",))

    # Then: authenticated run residue is ignored rather than rediscovered as product source
    assert residue.is_symlink()
