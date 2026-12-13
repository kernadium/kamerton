"""Approved duplicate tests run once, under coverage, in development and release verification."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_quality import gate_execution, gate_registry, unrun_tests
from kamerton_quality.coverage_core.coverage_gate import write_canonical_json
from kamerton_quality.coverage_evidence import coverage_observations, coverage_parts_annex
from kamerton_quality.coverage_execution import coverage_execution, coverage_execution_dependencies
from kamerton_quality.decision_contracts import numerics_profile_check
from kamerton_quality.decision_contracts.decision_contract_errors import DecisionContractError
from kamerton_quality.development.development_runtime import RuntimeIdentity
from kamerton_quality.gate_registry import CoveredTests, QualityComponent, SourceBudgets
from kamerton_quality.language_verification import capture, model, release, session, workflow

from tools.quality.tests.checker_controls.numerics_profile_test_support import (
    stub_passing_numerics_profile,
)

_RUNTIME = RuntimeIdentity("sha256:" + "1" * 64, {"python": "actual-fixture"}, "kernel", "driver")
_INPUT = "a" * 64
_COMMANDS = [{"id": "python_triton_coverage_run", "argv": ["covered"], "observed_exit": 0}]
_CONTEXT = {
    "source_commit": "a" * 40,
    "source_tree": "b" * 40,
    "runtime_sha256": "c" * 64,
    "execution_environment_sha256": "d" * 64,
    "local_environment_sha256": "e" * 64,
}
_APPROVED = {
    ("python_triton", 1): "python_triton_coverage_run",
    ("dotnet_optimized", 0): "dotnet_coverlet_optimized_json",
}


def _language(identifier: str, component: str) -> model.Language:
    return model.Language(
        identifier,
        (
            QualityComponent(
                component,
                "interpreted",
                Path(component),
                {"test": (("test",),)},
                SourceBudgets(450, 80, 300, 10),
            ),
        ),
    )


def _session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> session.Session:
    monkeypatch.setattr(session, "require_unchanged", lambda *_args: _RUNTIME)
    monkeypatch.setattr(gate_registry, "approved_duplicate_tests", lambda _root: _APPROVED)
    monkeypatch.setattr(capture, "reuse_context", lambda _inputs: {"context": "before"})
    state = SimpleNamespace(root=tmp_path, bound=(_INPUT, {}), environment={})
    return session.Session(
        cast(coverage_execution._RunState, state), _RUNTIME, {}, (), tmp_path, ()
    )


def _record(
    seen: list[str],
    covered: list[CoveredTests | None],
    coverage_passes: bool,
    commands: Sequence[Mapping[str, object]] | None = _COMMANDS,
) -> tuple[Callable[..., tuple[bool, None]], Callable[..., tuple[object, tuple[str, ...]]]]:
    def ordinary(
        _root: Path,
        _language: model.Language,
        _comparison: str,
        output: Path,
        tests: CoveredTests | None = None,
    ) -> tuple[bool, None]:
        output.write_text("{}\n")
        seen.append("ordinary")
        covered.append(tests)
        return True, None

    def part(
        _inputs: object, _part_id: str, directory: Path, **_kwargs: object
    ) -> tuple[object, tuple[str, ...]]:
        seen.append("coverage")
        directory.mkdir()
        if commands is not None:
            write_canonical_json(directory / "execution.json", {"commands": list(commands)})
        return (object(), ()) if coverage_passes else (None, ("covered failure",))

    return ordinary, part


_PARTIAL_COMMANDS = (
    *_COMMANDS,
    {"id": "python_quality_coverage_run", "argv": ["failed"], "observed_exit": 1},
)
_FAILED_ONLY_COMMANDS = (
    {"id": "python_triton_coverage_run", "argv": ["covered"], "observed_exit": 1},
)


@pytest.mark.parametrize(
    ("coverage_passes", "commands", "proof"),
    (
        pytest.param(
            True,
            _COMMANDS,
            {"commands": _COMMANDS, "coverage_input_sha256": _INPUT},
            id="passes",
        ),
        pytest.param(
            False,
            _PARTIAL_COMMANDS,
            {"commands": list(_PARTIAL_COMMANDS), "coverage_input_sha256": _INPUT},
            id="partial-failure-retains-passing-commands",
        ),
        pytest.param(False, _FAILED_ONLY_COMMANDS, None, id="all-commands-failed"),
        pytest.param(False, None, None, id="missing-execution-record"),
    ),
)
def test_should_hand_the_coverage_proof_to_the_ordinary_pass_when_a_language_has_approved_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    coverage_passes: bool,
    commands: Sequence[Mapping[str, object]] | None,
    proof: Mapping[str, object] | None,
) -> None:
    # Given: Python, whose Triton test 1 is an approved duplicate of its coverage run.
    current = _session(tmp_path, monkeypatch)
    seen: list[str] = []
    covered: list[CoveredTests | None] = []
    ordinary, part = _record(seen, covered, coverage_passes, commands)
    monkeypatch.setattr(capture, "run_ordinary", ordinary)
    monkeypatch.setattr(capture, "run_part", part)
    # When: the language is collected.
    row = workflow._collect(_language("python", "python_triton"), current, "base")
    # Then: coverage runs first; passing observations survive partial part failure while failed-only
    # or missing execution records supply no proof, and the ordinary verdict still stands.
    assert seen == ["coverage", "ordinary"] and row.ordinary_passed
    (tests,) = covered
    assert tests is not None and tests.approved == {
        ("python_triton", 1): _APPROVED[("python_triton", 1)]
    }
    assert tests.proof == proof
    assert row.errors == (() if coverage_passes else ("covered failure",))


def test_should_keep_the_ordinary_pass_first_when_a_language_has_no_approved_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Julia, whose coverage pass runs another configuration and is not on the list.
    current = _session(tmp_path, monkeypatch)
    seen: list[str] = []
    covered: list[CoveredTests | None] = []
    ordinary, part = _record(seen, covered, coverage_passes=True)
    monkeypatch.setattr(capture, "run_ordinary", ordinary)
    monkeypatch.setattr(capture, "run_part", part)
    # When: the language is collected.
    workflow._collect(_language("julia", "julia"), current, "base")
    # Then: both passes run in the old order and nothing is reused.
    assert seen == ["ordinary", "coverage"] and covered == [None]


@pytest.mark.parametrize(
    ("row", "success"),
    (
        pytest.param({"observed_exit": 0}, True, id="ran-and-passed"),
        pytest.param(
            {
                "observed_exit": None,
                "disposition": "reused_successful_coverage",
                "coverage_observed_exit": 0,
            },
            True,
            id="reused-successful-coverage",
        ),
        pytest.param(
            {
                "observed_exit": None,
                "disposition": "reused_successful_coverage",
                "coverage_observed_exit": 1,
            },
            False,
            id="reused-failed-coverage",
        ),
        pytest.param({"observed_exit": None}, False, id="no-exit"),
    ),
)
def test_should_retain_a_pass_only_from_a_success_when_a_recorded_result_is_judged(
    row: Mapping[str, object], success: bool
) -> None:
    # Given: one recorded ordinary result.
    # When: retained-pass validation judges it.
    observed = gate_execution._recorded_success(row)
    # Then: only a zero exit or a reuse of a successful covered run counts.
    assert observed is success


def _release_fixture(
    monkeypatch: pytest.MonkeyPatch,
    receipt_commands: Sequence[Mapping[str, object]],
) -> None:
    monkeypatch.setattr(release, "_context", lambda _root: {"source": "current"})
    monkeypatch.setattr(coverage_parts_annex, "refuse_full_run_annex", lambda _root: None)
    monkeypatch.setattr(
        coverage_execution_dependencies, "registered_commands", lambda _root: ({"id": "c"},)
    )
    monkeypatch.setattr(release, "approved_duplicate_tests", lambda _root: _APPROVED)
    monkeypatch.setattr(coverage_observations, "current_reuse_context", lambda _root: _CONTEXT)
    monkeypatch.setattr(unrun_tests, "find_findings", lambda _root: [])
    stub_passing_numerics_profile(monkeypatch)

    def collect(
        root: Path,
        *,
        observe: Callable[[Sequence[Mapping[str, object]]], None],
        preflight: Callable[[str], None],
        **_options: object,
    ) -> int:
        preflight("source_runtime_admitted")
        observe(tuple(_COMMANDS))
        receipt = {
            "commands": list(receipt_commands),
            "coverage_input_sha256": _INPUT,
            "status": "passed",
            "test_reuse_context": _CONTEXT,
        }
        write_canonical_json(root / "build/coverage/runner-observations.json", receipt)
        return 0

    monkeypatch.setattr(coverage_execution, "_run_execute_locked", collect)


@pytest.mark.parametrize(
    ("receipt_commands", "proof"),
    (
        pytest.param(
            _COMMANDS, {"commands": _COMMANDS, "coverage_input_sha256": _INPUT}, id="this-run"
        ),
        pytest.param([{**_COMMANDS[0], "argv": ["older"]}], None, id="other-run-receipt"),
    ),
)
def test_should_hand_its_own_coverage_proof_to_the_ordinary_stage_when_a_release_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    receipt_commands: Sequence[Mapping[str, object]],
    proof: Mapping[str, object] | None,
) -> None:
    # Given: a release whose coverage stage passed and wrote its receipt.
    _release_fixture(monkeypatch, receipt_commands)
    covered: list[CoveredTests | None] = []

    def ordinary(tests: CoveredTests | None) -> bool:
        covered.append(tests)
        return True

    # When: the release runs both stages.
    release.run(tmp_path, ordinary, tmp_path / "build/release")
    # Then: the ordinary stage gets the approved rows and this run's proof; a receipt whose
    # commands are not this run's gives no proof, so those tests run again.
    (tests,) = covered
    assert tests is not None and tests.approved == _APPROVED and tests.proof == proof
    tests.require_same_context()


def test_should_refuse_reuse_in_release_when_the_context_changed_after_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a release whose reuse context changes after its coverage stage.
    _release_fixture(monkeypatch, _COMMANDS)
    covered: list[CoveredTests | None] = []

    def ordinary(tests: CoveredTests | None) -> bool:
        covered.append(tests)
        return True

    release.run(tmp_path, ordinary, tmp_path / "build/release")
    monkeypatch.setattr(
        coverage_observations,
        "current_reuse_context",
        lambda _root: {**_CONTEXT, "runtime_sha256": "f" * 64},
    )
    (tests,) = covered
    assert tests is not None
    # When: a reused row checks the context.
    with pytest.raises(Exception, match="reuse context differs"):
        tests.require_same_context()
    # Then: the refusal makes that row run its test (see the gate execution tests).
    assert json.loads((tmp_path / "build/release/report.json").read_text())["status"] == "passed"


def test_should_fail_the_release_when_a_test_file_is_run_by_no_registered_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a release whose coverage and ordinary stages pass, and one unrun test file.
    _release_fixture(monkeypatch, _COMMANDS)
    finding = "UNRUN_TEST_FILE src/python/example/tests/test_unrun.py"
    monkeypatch.setattr(unrun_tests, "find_findings", lambda _root: [finding])
    # When: the release runs both stages.
    status = release.run(tmp_path, lambda _tests: True, tmp_path / "build/release")
    # Then: the release fails and its report names the file.
    report = json.loads((tmp_path / "build/release/report.json").read_text())
    assert status == 1 and report["status"] == "failed"
    assert report["unrun_tests"] == {"status": "failed", "findings": [finding]}


def test_should_fail_the_release_and_report_the_error_when_the_unrun_test_check_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a release whose coverage and ordinary stages pass, and a check that cannot trace.
    _release_fixture(monkeypatch, _COMMANDS)

    def cannot_trace(_root: Path) -> list[str]:
        raise gate_registry.RegistryError("pytest collection failed")

    monkeypatch.setattr(unrun_tests, "find_findings", cannot_trace)
    # When: the release runs both stages.
    status = release.run(tmp_path, lambda _tests: True, tmp_path / "build/release")
    # Then: the release fails and its report carries the error.
    report = json.loads((tmp_path / "build/release/report.json").read_text())
    assert status == 1 and report["status"] == "failed"
    assert report["unrun_tests"] == {
        "status": "failed",
        "error_type": "RegistryError",
        "error": "pytest collection failed",
    }


def test_should_fail_the_release_when_the_numerics_profile_check_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a release whose coverage, ordinary, and unrun checks pass, but NUMERICS-001 drifts.
    _release_fixture(monkeypatch, _COMMANDS)

    def drift(_root: Path) -> numerics_profile_check.InstalledNumericsProfile:
        raise DecisionContractError("NUMERICS_PROFILE_DRIFT", "numpy mismatch")

    monkeypatch.setattr(numerics_profile_check, "validate_numerics_generation_profile", drift)
    # When: the release verification executes.
    status = release.run(tmp_path, lambda _tests: True, tmp_path / "build/release")
    # Then: the release fails closed and records the exact profile error in report.json.
    report = json.loads((tmp_path / "build/release/report.json").read_text())
    assert status == 1 and report["status"] == "failed"
    assert report["numerics_profile"] == {
        "status": "failed",
        "error_type": "DecisionContractError",
        "error": "NUMERICS_PROFILE_DRIFT: numpy mismatch",
    }
