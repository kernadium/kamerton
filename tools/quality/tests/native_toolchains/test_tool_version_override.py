"""Explicit non-release continue switch on tool version mismatch; release mode always stops."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_build import cli, doctor, execution, native_rows
from kamerton_build.prerequisites import host_prerequisites
from kamerton_build.registry import BuildError, Registry
from kamerton_quality.coverage_rust import coverage_rust_environment

from tools.quality.tests.build_frontdoor.build_frontdoor_support import (
    matching_tool_versions,
    populate_fixture_rocm_sdk,
    populate_fixture_rust_homes,
    repository,
)

_USAGE = 2
_PREREQUISITE = 3


def _stub_mismatched_node(
    registry: Registry,
    monkeypatch: pytest.MonkeyPatch,
    *,
    observed_node: str = "v26.15.0",
    missing_tool: str | None = None,
) -> None:
    versions = matching_tool_versions(registry)
    versions["node"] = observed_node
    populate_fixture_rust_homes(registry.root, monkeypatch)
    monkeypatch.delenv(host_prerequisites.BROWSER_ENV_VAR, raising=False)

    def probe(argv: list[str], _root: str) -> tuple[bool, str]:
        if missing_tool is not None and argv[0] == missing_tool:
            return False, f"Missing {missing_tool}"
        if "--dump-dom" in argv:
            return True, "<html><head></head><body></body></html>"
        if argv[:2] == ["rustup", "run"]:
            return True, f"cargo {registry.version('rust')}"
        if argv[0] in versions:
            return True, versions[argv[0]]
        return True, f"Python {registry.version('python')}.10"

    monkeypatch.setattr(doctor, "_probe", probe)
    missing_names = (
        frozenset(host_prerequisites.BROWSER_CANDIDATES)
        if missing_tool == "chromium-browser"
        else ({missing_tool} if missing_tool is not None else frozenset())
    )
    monkeypatch.setattr(
        "kamerton_build.doctor.shutil.which",
        lambda name: None if name in missing_names else "/fixture/tool",
    )


def test_should_hard_stop_by_default_when_exact_tool_version_mismatches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: all Rust and Python tools installed, except Node is a newer exact mismatch (v26.15.0).
    registry = repository(tmp_path)
    _stub_mismatched_node(registry, monkeypatch, observed_node="v26.15.0")
    # When: doctor runs without the override switch (the default used by trains and releases).
    code = cli.main(
        ["doctor", "--engine", "rust_educational", "--json", "--repository-root", str(tmp_path)]
    )
    envelope = json.loads(capsys.readouterr().out)
    # Then: default strictly stops with exit 3 and still records the exact observed version.
    assert code == _PREREQUISITE
    assert envelope["status"] == "failed"
    assert envelope["data"]["tool_version_mismatch_allowed"] is False
    assert envelope["data"]["observed_tool_versions"]["rust:node"] == "26.15.0"


def test_should_warn_and_continue_as_non_release_when_mismatch_override_is_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: all Rust and Python tools installed, except Node is a newer exact mismatch (v26.15.0).
    registry = repository(tmp_path)
    _stub_mismatched_node(registry, monkeypatch, observed_node="v26.15.0")
    # When: doctor runs with the explicit --allow-tool-version-mismatch switch.
    code = cli.main(
        [
            "doctor",
            "--engine",
            "rust_educational",
            "--allow-tool-version-mismatch",
            "--json",
            "--repository-root",
            str(tmp_path),
        ]
    )
    output = capsys.readouterr()
    envelope = json.loads(output.out)
    data = envelope["data"]
    # Then: it warns, records exact observed versions, marks not release evidence, and continues.
    assert code == 0
    assert envelope["status"] == "success"
    assert "WARNING:" in output.err
    assert "NOT release evidence" in output.err
    assert "26.15.0" in output.err
    assert data["tool_version_mismatch_allowed"] is True
    assert data["release_evidence"] is False
    assert data["release_eligibility"] == "not_release_evidence"
    assert data["observed_tool_versions"]["rust:node"] == "26.15.0"
    assert data["observed_tool_versions"]["python:node"] == "26.15.0"
    assert any(
        item["tool"] == "node" and item["observed_version"] == "26.15.0"
        for item in data["tool_version_mismatches"]
    )
    assert all(row["status"] == "mismatched_allowed" for row in data["toolchains"])


def test_should_still_hard_stop_when_override_is_passed_but_a_tool_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: chromium-browser is absent (not merely a mismatched version).
    registry = repository(tmp_path)
    _stub_mismatched_node(
        registry, monkeypatch, observed_node="v26.15.0", missing_tool="chromium-browser"
    )
    # When: doctor runs with --allow-tool-version-mismatch.
    code = cli.main(
        [
            "doctor",
            "--engine",
            "rust_educational",
            "--allow-tool-version-mismatch",
            "--json",
            "--repository-root",
            str(tmp_path),
        ]
    )
    envelope = json.loads(capsys.readouterr().out)
    # Then: missing tools still hard-stop even when the mismatch override is passed.
    assert code == _PREREQUISITE
    assert envelope["status"] == "failed"
    rust = next(row for row in envelope["data"]["toolchains"] if row["family"] == "rust")
    assert rust["status"] == "missing_or_mismatched"
    assert "chromium-browser" in rust["missing_tools"]


def test_should_refuse_override_when_full_release_verification_is_requested(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a repository ready to invoke release verification (--full).
    repository(tmp_path)
    # When: --allow-tool-version-mismatch is combined with check --full.
    code = cli.main(
        [
            "check",
            "--full",
            "--allow-tool-version-mismatch",
            "--comparison-ref",
            "main",
            "--release-output",
            "build/release-check",
            "--repository-root",
            str(tmp_path),
            "--json",
        ]
    )
    envelope = json.loads(capsys.readouterr().out)
    # Then: release mode refuses the override unconditionally with exit code 2.
    assert code == _USAGE
    assert envelope["status"] == "failed"
    assert "--full" in envelope["errors"][0]["message"]
    assert "--allow-tool-version-mismatch" in envelope["errors"][0]["message"]


def test_should_propagate_non_release_marker_when_setup_and_native_use_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a mismatched Node version, captured child seams, and an engine selection.
    registry = repository(tmp_path)
    _stub_mismatched_node(registry, monkeypatch, observed_node="v26.15.0")
    monkeypatch.setattr(execution, "run_command", lambda *_args, **_kwargs: 0)
    monkeypatch.setattr(execution, "_quality_ready", lambda *_args: None)
    monkeypatch.setattr(execution, "source_banner", lambda _root: "source: fixture, worktree clean")
    monkeypatch.setattr(
        coverage_rust_environment, "registered_gate_inputs", lambda *_args, **_kwargs: {}
    )
    monkeypatch.setattr(native_rows, "run_logged", lambda *_args, **_kwargs: 0)
    rows = registry.select(None, "rust_educational")
    # When: default setup/build refuse, while explicit override runs both and emits warnings.
    with pytest.raises(BuildError, match="Missing/mismatched toolchain"):
        execution.setup(registry, rows)
    with pytest.raises(BuildError, match="Missing/mismatched toolchain"):
        execution.native(registry, rows, "build", "cpu")
    setup_result = execution.setup(registry, rows, allow_version_mismatch=True)
    native_result = execution.native(
        registry,
        rows,
        "build",
        "cpu",
        execution.NativeOptions(allow_tool_version_mismatch=True),
    )
    stderr = capsys.readouterr().err
    # Then: both warn, record exact observed versions, and explicitly mark not release evidence.
    assert "WARNING:" in stderr
    assert "NOT release evidence" in stderr
    for result in (setup_result, native_result):
        assert result["release_evidence"] is False
        assert result["release_eligibility"] == "not_release_evidence"
        assert result["tool_version_mismatch_allowed"] is True
        assert result["observed_tool_versions"]["rust:node"] == "26.15.0"
        assert any(item["tool"] == "node" for item in result["tool_version_mismatches"])
        assert result["warnings"]


def _stub_matched_runs(registry: Registry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.delenv(host_prerequisites.BROWSER_ENV_VAR, raising=False)
    populate_fixture_rust_homes(registry.root, monkeypatch)
    fixture_rocm = populate_fixture_rocm_sdk(tmp_path / ".fixture-rocm")
    monkeypatch.setattr("kamerton_build.rocm_environment.DEFAULT_ROCM_ROOT", fixture_rocm)
    monkeypatch.setenv("PATH", (fixture_rocm / "bin").as_posix())
    fixture_llvm_data = tmp_path / ".fixture-llvm-data"
    fixture_llvm_cache = tmp_path / ".fixture-llvm-cache"
    (fixture_llvm_data / "tracel/tracel-llvm-23.1.0-4").mkdir(parents=True, exist_ok=True)
    fixture_llvm_cache.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("KAMERTON_LLVM_DATA_HOME", fixture_llvm_data.as_posix())
    monkeypatch.setenv("KAMERTON_LLVM_BUNDLE_CACHE", fixture_llvm_cache.as_posix())
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    versions = matching_tool_versions(registry)
    versions["chromium-browser"] = "Chromium 158.0.8127.36"

    def probe(argv: list[str], _root: str) -> tuple[bool, str]:
        if "--dump-dom" in argv:
            return True, "<html><head></head><body></body></html>"
        if argv == ["hipconfig", "--rocmpath"]:
            return True, fixture_rocm.as_posix()
        if argv[:2] == ["rustup", "run"]:
            return True, f"cargo {registry.version('rust')}"
        primary = {
            "cmake": "cmake version 4.3.0",
            "dotnet": registry.version("dotnet"),
            "julia": f"julia version {registry.version('julia')}",
            "mojo": f"Mojo {registry.version('mojo')}",
        }
        return True, primary.get(
            argv[0], versions.get(argv[0], f"Python {registry.version('python')}.10")
        )

    monkeypatch.setattr(doctor, "_probe", probe)
    monkeypatch.setattr("kamerton_build.doctor.shutil.which", lambda _name: "/fixture/tool")
    monkeypatch.setenv("Kokkos_ROOT", str(tmp_path / "kokkos"))
    monkeypatch.setattr(execution, "run_command", lambda *_args, **_kwargs: 0)
    monkeypatch.setattr(execution, "_quality_ready", lambda *_args: None)
    monkeypatch.setattr(execution, "selected_quality_host", lambda _root: True)
    monkeypatch.setattr(execution, "source_banner", lambda _root: "source: fixture, worktree clean")
    monkeypatch.setattr(execution, "run_verification", lambda *_args, **_kwargs: 0)
    monkeypatch.setattr(
        coverage_rust_environment, "registered_gate_inputs", lambda *_args, **_kwargs: {}
    )
    monkeypatch.setattr(native_rows, "run_logged", lambda *_args, **_kwargs: 0)


@pytest.mark.parametrize(
    "mode",
    (
        pytest.param(("--changed", "--development-output", "build/dev"), id="changed"),
        pytest.param(("--full", "--release-output", "build/rel"), id="full"),
    ),
)
@pytest.mark.parametrize(
    "mismatch",
    (
        pytest.param(("node", "v26.15.0", "python, rust"), id="exact-node-mismatch"),
        pytest.param(
            ("chromium-browser", "Chromium 156.9rc1", "rust"), id="range-chromium-mismatch"
        ),
    ),
)
def test_should_refuse_integrated_check_before_launching_verifier_when_tool_mismatches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: tuple[str, str, str],
    mismatch: tuple[str, str, str],
) -> None:
    # Given: an integrated --changed or --full check with one mismatched registered host tool.
    registry = repository(tmp_path)
    _stub_matched_runs(registry, tmp_path, monkeypatch)
    mismatched_tool, observed_output, expected_families = mismatch
    original_probe = doctor._probe
    monkeypatch.setattr(
        doctor,
        "_probe",
        lambda argv, root: (
            (True, observed_output)
            if argv[0] == mismatched_tool and "--dump-dom" not in argv
            else original_probe(argv, root)
        ),
    )
    launched: list[list[str]] = []

    def record_launch(_root: Path, argv: list[str], *, supervised: bool = False) -> int:
        del supervised
        launched.append(argv)
        return 0

    monkeypatch.setattr(execution, "run_verification", record_launch)
    mode_flag, output_flag, output_dir = mode
    # When: public integrated check runs without the non-release override flag.
    code = cli.main(
        [
            "check",
            mode_flag,
            output_flag,
            output_dir,
            "--comparison-ref",
            "a" * 40,
            "--repository-root",
            str(tmp_path),
            "--json",
        ]
    )
    envelope = json.loads(capsys.readouterr().out)
    # Then: strict admission fails closed (exit 3) on only the mismatched family without launching.
    assert code == _PREREQUISITE
    assert envelope["status"] == "failed"
    assert (
        envelope["errors"][0]["message"]
        == f"Missing/mismatched toolchain: {expected_families}; run doctor."
    )
    assert launched == []


def test_should_record_exact_observed_versions_when_normal_matched_runs_succeed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: matching in-range and exact tools (no override requested) and captured execution seams.
    registry = repository(tmp_path)
    _stub_matched_runs(registry, tmp_path, monkeypatch)
    rows = registry.select(None, "rust_educational")
    # When: normal matched setup, native build, --full and --changed checks run without override.
    setup_result = execution.setup(registry, rows)
    native_result = execution.native(registry, rows, "build", "cpu")
    full_code = cli.main(
        [
            "check",
            "--full",
            "--comparison-ref",
            "a" * 40,
            "--release-output",
            "build/rel",
            "--repository-root",
            str(tmp_path),
            "--json",
        ]
    )
    full_result = json.loads(capsys.readouterr().out)["data"]
    changed_code = cli.main(
        [
            "check",
            "--changed",
            "--comparison-ref",
            "a" * 40,
            "--development-output",
            "build/dev",
            "--repository-root",
            str(tmp_path),
            "--json",
        ]
    )
    changed_result = json.loads(capsys.readouterr().out)["data"]
    # Then: every matched result records exact observed versions without override semantics.
    assert full_code == 0 and changed_code == 0
    assert full_result["release_evidence"] is True
    assert changed_result["release_evidence"] is False
    assert "release_eligibility" not in full_result
    for result in (setup_result, native_result, full_result, changed_result):
        assert result["tool_version_mismatch_allowed"] is False
        assert "warnings" not in result
        assert "tool_version_mismatches" not in result
        observed = result["observed_tool_versions"]
        assert observed["rust"] == "1.100.1"
        assert observed["rust:chromium-browser"] == "158.0.8127.36"
        assert observed["rust:node"] == "26.14.0"
        assert observed["python"] == "3.14.10"
    expected_rocm_clang = (
        "24.0.0git (https://github.com/ROCm/llvm-project.git "
        "bdc35841c97ff51400273b91d7bc05c96e19c2d9)"
    )
    for integrated in (full_result, changed_result):
        observed_all = integrated["observed_tool_versions"]
        assert observed_all["cpp:clang-format"] == "23.1.6"
        assert observed_all["cpp:/opt/rocm/lib/llvm/bin/clang++"] == expected_rocm_clang
