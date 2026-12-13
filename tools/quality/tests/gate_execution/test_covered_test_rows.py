"""Approved duplicate test rows reuse their covered run; a refused reuse runs the test itself."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import NoReturn

import pytest
from kamerton_quality import gate_registry
from kamerton_quality.coverage_core.coverage_gate import CoverageError
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.coverage_evidence.coverage_raw_bindings import reused_test_disposition
from kamerton_quality.gate_registry import CoveredTests, QualityComponent, SourceBudgets

_COVERAGE_ID = "fixture_coverage_run"
_APPROVED = {("smoke_harness", 0): _COVERAGE_ID}
_PROOF: Mapping[str, object] = {
    "commands": [{"id": _COVERAGE_ID, "argv": ["covered"], "observed_exit": 0}],
    "coverage_input_sha256": "a" * 64,
}


def _components(marker: Path) -> tuple[QualityComponent, ...]:
    """One approved test row and one test row outside the list; each leaves a marker if run."""
    test = (sys.executable, "-c", "import sys; open(sys.argv[1], 'a').write(sys.argv[2])")
    return (
        QualityComponent(
            "smoke_harness",
            "interpreted",
            Path("tools/quality"),
            {"test": ((*test, str(marker), "approved;"), (*test, str(marker), "other;"))},
            SourceBudgets(450, 80, 300, 10),
        ),
    )


def _same_context() -> None:
    """The five-field reuse context is unchanged."""


def _changed_context() -> NoReturn:
    raise CoverageError("COV001_STALE_INTEGRITY_RECEIPT", "coverage test reuse context differs")


def _run(tmp_path: Path, covered: CoveredTests) -> tuple[bool, list[Mapping[str, object]], str]:
    marker, logs = tmp_path / "launched", tmp_path / "logs"
    logs.mkdir()
    rows: list[Mapping[str, object]] = []
    passed = gate_registry.run_registered_gates(
        tmp_path,
        _components(marker),
        recording=gate_registry.GateRecording(
            logs, lambda _row, observation: rows.append(observation), covered
        ),
    )
    return passed, rows, marker.read_text() if marker.exists() else ""


def test_should_reuse_the_covered_result_without_launching_when_the_proof_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a proof the existing matcher accepts for the approved row.
    matched: list[tuple[str, ...]] = []

    def accept(
        proof: Mapping[str, object], command: tuple[str, ...], coverage_id: str, **_options: object
    ) -> Mapping[str, object]:
        matched.append(command)
        return reused_test_disposition(proof["coverage_input_sha256"], coverage_id)

    monkeypatch.setattr(coverage_observations, "reuse_observation", accept)
    # When: the registered tests run with the covered run.
    passed, rows, launched = _run(tmp_path, CoveredTests(_APPROVED, _PROOF, _same_context))
    # Then: the approved row reuses the covered result and is never launched; the other runs.
    assert passed and launched == "other;" and len(matched) == 1
    assert rows[0]["disposition"] == "reused_successful_coverage"
    assert rows[1]["observed_exit"] == 0 and "reuse_refused" not in rows[1]


@pytest.mark.parametrize(
    ("proof", "context", "reason"),
    (
        pytest.param(None, _same_context, "observation is missing", id="missing-proof"),
        pytest.param(
            {**_PROOF, "commands": [{"id": _COVERAGE_ID, "argv": ["covered"], "observed_exit": 1}]},
            _same_context,
            "missing or unsuccessful",
            id="failed-covered-run",
        ),
        pytest.param(_PROOF, _changed_context, "reuse context differs", id="changed-context"),
    ),
)
def test_should_run_the_test_and_record_why_when_reuse_is_refused(
    tmp_path: Path,
    proof: Mapping[str, object] | None,
    context: Callable[[], None],
    reason: str,
) -> None:
    # Given: an approved row whose covered result is missing, failed or from another context.
    covered = CoveredTests(_APPROVED, proof, context)
    # When: the registered tests run with the covered run.
    passed, rows, launched = _run(tmp_path, covered)
    # Then: the test runs itself and passes on its own; the refusal is recorded as a finding in
    # its result and in its own log beside the command logs.
    assert passed and launched == "approved;other;"
    assert reason in str(rows[0]["reuse_refused"]) and rows[0]["observed_exit"] == 0
    refusal = (tmp_path / "logs/smoke_harness.test.0.reuse-refused.log").read_text()
    assert reason in refusal and "reuse_refused" not in rows[1]


def test_should_run_the_test_and_record_the_mismatch_when_the_matcher_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a covered result whose command differs from the ordinary row.
    def refuse(*_args: object, **_options: object) -> NoReturn:
        raise gate_registry.RegistryError("coverage test reuse scope or configuration differs")

    monkeypatch.setattr(coverage_observations, "reuse_observation", refuse)
    # When: the registered tests run with the covered run.
    passed, rows, launched = _run(tmp_path, CoveredTests(_APPROVED, _PROOF, _same_context))
    # Then: the mismatch is a recorded finding and the test's own run decides.
    assert passed and launched == "approved;other;"
    assert "scope or configuration differs" in str(rows[0]["reuse_refused"])


def test_should_read_the_approved_rows_when_cov001_lists_them(tmp_path: Path) -> None:
    # Given: a COV-001 decision listing one approved duplicate test command.
    decision = tmp_path / "spec/decisions/COV-001.json"
    decision.parent.mkdir(parents=True)
    row = {"component_id": "dotnet_optimized", "coverage_command_id": "x", "test_command_index": 0}
    decision.write_text(
        json.dumps({"execution": {"test_reuse": {"approved_duplicate_commands": [row]}}})
    )
    # When: the approved rows are read.
    approved = gate_registry.approved_duplicate_tests(tmp_path)
    # Then: the row maps to its coverage command; a malformed list is refused.
    assert approved == {("dotnet_optimized", 0): "x"}
    decision.write_text(json.dumps({"execution": {"test_reuse": {}}}))
    with pytest.raises(gate_registry.RegistryError, match="approved duplicate"):
        gate_registry.approved_duplicate_tests(tmp_path)
