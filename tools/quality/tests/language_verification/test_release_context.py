"""Release uses current execution observations and holds one context/lock across both stages."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pytest
from kamerton_quality import cli
from kamerton_quality.coverage_core.coverage_gate import write_canonical_json
from kamerton_quality.coverage_execution import coverage_execution
from kamerton_quality.coverage_execution.coverage_outer import (
    CoverageOuterRunActiveError,
    outer_run_lock,
)
from kamerton_quality.gate_registry import CoveredTests, RegistryError, load_json_object
from kamerton_quality.language_verification import release

from tools.quality.tests.build_frontdoor.fail_fast.fail_fast_test_support import (
    setup_release_context,
)

_setup = setup_release_context


def test_should_preserve_both_failures_when_covered_and_ordinary_stages_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Current admitted collection and ordinary CI fail independently under one lock.
    _setup(monkeypatch)
    seen: list[str] = []
    output = tmp_path / "build/release"

    def collect(
        _root: Path,
        *,
        observe: Callable[[Sequence[Mapping[str, object]]], None],
        preflight: Callable[[str], None],
        log_directory: Path,
        **_kwargs: object,
    ) -> int:
        assert log_directory == output / "coverage-command-logs" and log_directory.is_dir()
        seen.append("covered")
        with pytest.raises(CoverageOuterRunActiveError), outer_run_lock(tmp_path):
            pytest.fail("covered stage lost the spanning outer lock")
        preflight("source_runtime_admitted")
        preflight("coverage_collection")
        observe(({"id": "coverage_census", "observed_exit": 0},))
        raise ValueError("covered-test failure")

    def ordinary(_covered: CoveredTests | None) -> bool:
        seen.append("ordinary")
        with pytest.raises(CoverageOuterRunActiveError), outer_run_lock(tmp_path):
            pytest.fail("ordinary stage lost the spanning outer lock")
        raise ValueError("ordinary-test failure")

    monkeypatch.setattr(coverage_execution, "_run_execute_locked", collect)
    # When: Fresh release executes both stages rather than borrowing any development state.
    status = release.run(tmp_path, ordinary, output)
    report = load_json_object(output / "report.json")
    # Then: Both exact causal errors survive in the durable failed release report.
    assert status == 1 and seen == ["covered", "ordinary"]
    assert report["coverage"] == {
        "status": "failed",
        "error_type": "ValueError",
        "error": "covered-test failure",
        "step": "coverage_collection",
    }
    assert report["ordinary"] == {
        "status": "failed",
        "error_type": "ValueError",
        "error": "ordinary-test failure",
    }


def test_should_ignore_stale_runner_file_when_current_runtime_admission_never_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: An old successful runner file cannot stand in for this invocation's admission.
    _setup(monkeypatch)
    write_canonical_json(
        tmp_path / "build/coverage/runner-observations.json",
        {"commands": [{"id": "coverage_census", "observed_exit": 0}]},
    )

    def fail(_root: Path, **_kwargs: object) -> int:
        raise ValueError("runtime admission unavailable")

    monkeypatch.setattr(coverage_execution, "_run_execute_locked", fail)
    # When: The fresh full invocation never supplies its in-memory admitted observations.
    output = tmp_path / "build/release"
    status = release.run(
        tmp_path, lambda _covered: pytest.fail("ordinary bypassed runtime admission"), output
    )
    # Then: No mtime or historical pass authorizes ordinary execution.
    assert status == 1
    assert load_json_object(output / "report.json")["ordinary"] == {
        "status": "unavailable",
        "reason": "current source/runtime admission did not complete",
    }


def test_should_reject_development_arguments_when_the_real_release_cli_is_called(
    tmp_path: Path,
) -> None:
    # Given: A real parsed release request tries to name a development pass state.
    arguments = cli.build_parser().parse_args(
        (
            "verify-languages",
            "--repository-root",
            str(tmp_path),
            "--comparison-ref",
            "base",
            "--release",
            "--development-state",
            "build/state.json",
        )
    )
    # When: The actual CLI dispatch guard validates release arguments before running anything.
    with pytest.raises(
        RegistryError, match="release verification accepts no development pass state"
    ):
        arguments.handler(arguments)
    # Then: No attempt, receipt or development-state file has been created.
    assert not (tmp_path / "build").exists()


def test_should_stop_ordinary_when_release_source_changes_after_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Real execution observation arrives but its source/runtime context changes.
    _setup(monkeypatch)
    contexts = iter(({"source": "before"}, {"source": "after"}))
    monkeypatch.setattr(release, "_context", lambda _root: next(contexts))

    def collect(
        _root: Path,
        *,
        observe: Callable[[Sequence[Mapping[str, object]]], None],
        preflight: Callable[[str], None],
        **_kwargs: object,
    ) -> int:
        preflight("source_runtime_admitted")
        observe(({"id": "coverage_census", "observed_exit": 0},))
        return 0

    monkeypatch.setattr(coverage_execution, "_run_execute_locked", collect)
    # When: The transition to ordinary CI compares actual before/after observations.
    output = tmp_path / "build/release"
    status = release.run(
        tmp_path, lambda _covered: pytest.fail("ordinary ran after source changed"), output
    )
    # Then: The coverage pass remains scoped; release fails mandatory source admission.
    assert status == 1
    assert "source/runtime changed" in str(
        load_json_object(output / "report.json")["admission_error"]
    )


def test_should_continue_ordinary_when_current_collector_input_binding_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Genuine source/runtime admission completed before collector-specific binding refused.
    _setup(monkeypatch)
    seen: list[str] = []

    def collect(_root: Path, *, preflight: Callable[[str], None], **_kwargs: object) -> int:
        preflight("source_runtime_admitted")
        preflight("coverage_input_binding")
        raise ValueError("coverage source census unavailable")

    def ordinary(_covered: CoveredTests | None) -> bool:
        seen.append("ordinary")
        return True

    monkeypatch.setattr(coverage_execution, "_run_execute_locked", collect)
    # When: Fresh release records the failed collector preflight and runs independent ordinary CI.
    output = tmp_path / "build/release"
    status = release.run(tmp_path, ordinary, output)
    report = load_json_object(output / "report.json")
    # Then: Ordinary succeeds in its own scope; the exact preflight failure still fails release.
    assert status == 1 and seen == ["ordinary"]
    assert report["ordinary"] == {"status": "passed"}
    assert report["coverage_preflight"] == {
        "status": "failed",
        "failed_or_unavailable_steps": ["coverage_census"],
        "setup_step": "coverage_input_binding",
    }
