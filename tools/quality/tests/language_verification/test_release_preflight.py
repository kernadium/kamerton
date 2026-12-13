"""The real full-run setup distinguishes admission from each collector-only phase."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.coverage_execution import coverage_execution as execution
from kamerton_quality.coverage_execution import coverage_execution_dependencies, coverage_failure
from kamerton_quality.coverage_rust import coverage_rust_lifecycle
from kamerton_quality.gate_registry import CoveredTests, load_json_object
from kamerton_quality.language_verification import release

from tools.quality.tests.language_verification.test_release_context import _setup


def _environment(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    native = execution._RunState(root, execution.default_coverage_paths(root), {}, True)
    monkeypatch.setattr(execution, "_prepare_environment", lambda *_args, **_kwargs: (native, ()))
    monkeypatch.setattr(coverage_failure, "recover_round", lambda _root: None)
    monkeypatch.setattr(execution, "_bind_run_input", lambda _state: None)
    monkeypatch.setattr(
        coverage_observations,
        "current_reuse_context",
        lambda *_args, **_kwargs: {},
    )
    monkeypatch.setattr(coverage_rust_lifecycle, "quarantine_after_failure", lambda *_args: None)


@pytest.mark.parametrize(
    "step",
    (
        pytest.param("coverage_round_recovery", id="recovery-after-admission"),
        pytest.param("coverage_input_binding", id="input-binding-after-admission"),
        pytest.param("coverage_reuse_context", id="reuse-context-after-admission"),
        pytest.param("coverage_round_initialization", id="forced-build-round-after-admission"),
    ),
)
def test_should_run_independent_ordinary_when_the_named_real_collector_setup_phase_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    # Given: Real setup ordering admits source/runtime before the selected collector-only failure.
    _setup(monkeypatch)
    _environment(tmp_path, monkeypatch)

    def fail(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("specific collector setup failure")

    targets = {
        "coverage_round_recovery": (coverage_failure, "recover_round"),
        "coverage_input_binding": (execution, "_bind_run_input"),
        "coverage_reuse_context": (coverage_observations, "current_reuse_context"),
        "coverage_round_initialization": (execution, "_initialize_dotnet_round"),
    }
    monkeypatch.setattr(*targets[step], fail)
    seen: list[str] = []

    def ordinary(_covered: CoveredTests | None) -> bool:
        seen.append("ordinary")
        return True

    # When: The real execution and preparation functions cross their actual phase callbacks.
    output = tmp_path / "build/release"
    status = release.run(tmp_path, ordinary, output)
    report = load_json_object(output / "report.json")
    # Then: The precise collector step fails release without mislabeling or skipping ordinary CI.
    assert status == 1 and seen == ["ordinary"]
    assert report["coverage"] == {
        "status": "failed",
        "error_type": "RuntimeError",
        "error": "specific collector setup failure",
        "step": step,
    }
    assert report["coverage_preflight"] == {
        "status": "failed",
        "failed_or_unavailable_steps": ["coverage_census"],
        "setup_step": step,
    }
    assert report["ordinary"] == {"status": "passed"}


def test_should_stop_all_rows_when_the_real_environment_admission_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: No collector preparation can authorize an unavailable runtime environment.
    _setup(monkeypatch)

    def fail(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("runtime host unavailable")

    monkeypatch.setattr(execution, "_prepare_environment", fail)
    monkeypatch.setattr(
        coverage_failure,
        "recover_round",
        lambda _root: pytest.fail("recovery bypassed environment admission"),
    )
    # When: Real full-run setup refuses before reaching its admitted callback.
    output = tmp_path / "build/release"
    status = release.run(
        tmp_path, lambda _covered: pytest.fail("ordinary bypassed admission"), output
    )
    report = load_json_object(output / "report.json")
    # Then: Both collection and ordinary are unavailable in this exact admission phase.
    assert status == 1
    assert report["coverage"] == {
        "status": "failed",
        "error_type": "RuntimeError",
        "error": "runtime host unavailable",
        "step": "source_runtime_admission",
    }
    assert report["ordinary"] == {
        "status": "unavailable",
        "reason": "current source/runtime admission did not complete",
    }
    assert "admission_error" not in report


def test_should_report_registry_phase_when_an_unexpected_precommand_error_occurs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Policy and identity admission succeed but command-registry orchestration raises.
    _setup(monkeypatch)

    def fail(_root: Path) -> None:
        raise IndexError("unexpected registry defect")

    monkeypatch.setattr(coverage_execution_dependencies, "registered_commands", fail)
    # When: Release catches the unexpected error without claiming an admission verdict.
    output = tmp_path / "build/release"
    status = release.run(
        tmp_path, lambda _covered: pytest.fail("ordinary used unknown commands"), output
    )
    report = load_json_object(output / "report.json")
    # Then: The exact failing orchestration phase and original exception remain visible.
    assert status == 1
    assert report["phase"] == "coverage_command_registry"
    assert report["orchestration_error"] == "IndexError: unexpected registry defect"
    assert "admission_error" not in report
