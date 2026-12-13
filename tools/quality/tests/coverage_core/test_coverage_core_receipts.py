"""Folded COV-001 and actual-core receipt controls, without any coverage collection."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest
import rfc8785
from kamerton_quality.coverage_core.coverage_floor_report import ENGINE_MINIMUM_BASIS_POINTS
from kamerton_quality.coverage_core.coverage_gate import CoverageError, canonical_json_bytes
from kamerton_quality.coverage_core.coverage_language_inputs import verify_python_configuration
from kamerton_quality.coverage_evidence import coverage_observations, coverage_parts_annex
from kamerton_quality.coverage_evidence.coverage_raw_bindings import CoverageArtifactError
from kamerton_quality.coverage_execution import coverage_execution_dependencies as dependencies
from kamerton_quality.coverage_execution import coverage_python_core as core

from tools.quality.tests.coverage_core.coverage_core_test_support import (
    install_decision,
    selected_core_record,
)

ROOT = Path(__file__).resolve().parents[4]
SUITE = "python_coverage_run"


def _install(root: Path) -> None:
    install_decision(root)
    target = root / "spec/coverage/python.coveragerc"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((ROOT / "spec/coverage/python.coveragerc").read_bytes())


def test_should_read_current_folded_leaves_when_full_run_has_no_standalone_annex(
    tmp_path: Path,
) -> None:
    # Given: current COV policy, with no development annex installed.
    _install(tmp_path)
    decision = json.loads((tmp_path / "spec/decisions/COV-001.json").read_bytes())
    # When: the existing part-policy accessor and full-run preflight read the selected decision.
    folded = coverage_parts_annex.load_parts_annex(tmp_path)
    coverage_parts_annex.refuse_full_run_annex(tmp_path)
    # Then: actual selected policy supplies the development-only part rules.
    assert folded["part_reuse"] == decision["execution"]["part_reuse"]
    assert folded["part_projection_report"] == decision["evidence"]["part_projection_report"]
    assert not (tmp_path / "spec/coverage-parts-annex.json").exists()


def test_should_ignore_standalone_annex_as_input_when_full_run_uses_folded_policy(
    tmp_path: Path,
) -> None:
    # Given: a folded decision plus standalone annex bytes not consumed by the selected policy.
    _install(tmp_path)
    before = coverage_parts_annex.load_parts_annex(tmp_path)
    annex = tmp_path / "spec/coverage-parts-annex.json"
    annex.write_bytes(b"unselected annex bytes")
    # When: the folded policy is read and full-run preparation is admitted.
    folded = coverage_parts_annex.load_parts_annex(tmp_path)
    coverage_parts_annex.refuse_full_run_annex(tmp_path)
    # Then: the selected source is COV-001, not the presence of a standalone annex file.
    assert folded == before


def test_should_refuse_missing_folded_leaf_when_standalone_annex_is_present(tmp_path: Path) -> None:
    # Given: COV-001 with one folded leaf absent and a standalone annex file present.
    _install(tmp_path)
    decision = tmp_path / "spec/decisions/COV-001.json"
    value = json.loads(decision.read_bytes())
    value["execution"].pop("part_reuse")
    decision.write_bytes(rfc8785.dumps(value))
    (tmp_path / "spec/coverage-parts-annex.json").write_bytes(b"unselected annex bytes")
    # When: the folded-policy reader tries to resolve its missing selected leaf.
    # Then: the standalone annex placement cannot conceal a malformed successor.
    with pytest.raises(CoverageArtifactError, match="incomplete"):
        coverage_parts_annex.load_parts_annex(tmp_path)


def test_should_preserve_component_floors_when_configuration_bytes_are_not_pinned() -> None:
    # Given: the current per-component policy and actual Python coverage configuration.
    decision = json.loads((ROOT / "spec/decisions/COV-001.json").read_bytes())
    text = (ROOT / "spec/coverage/python.coveragerc").read_text(encoding="utf-8")
    # When: settings and unchanged denominator/floor rules are inspected without collecting data.
    engine = decision["thresholds"]["per_engine"]["minimum_basis_points"]
    # Then: the engine floor remains; no overall minimum or copied configuration is required.
    assert engine == ENGINE_MINIMUM_BASIS_POINTS and "aggregate" not in decision["thresholds"]
    assert "timid" not in text and set(decision["coverage_configuration"]) == {"path"}
    verify_python_configuration(ROOT / "spec/coverage/python.coveragerc", decision)
    assert "partial_branches =\n    (?!)\n" in text
    assert decision["denominator"]["generated_source_exclusions"] == []
    assert decision["denominator"]["vendor_source_exclusions"] == []
    assert decision["execution"]["python_coverage_core"]["actual_core_required"] is True


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("missing", id="missing-actual"),
        pytest.param("unexpected_actual", id="unexpected-actual"),
        pytest.param("unjustified_slow", id="unjustified-slow"),
        pytest.param("forbidden_counts", id="forbidden-count-claim"),
    ],
)
def test_should_refuse_invalid_proof_when_current_selection_differs(
    mutation: str, tmp_path: Path
) -> None:
    # Given: an otherwise valid recorded fast selection with one broken proof property.
    record = selected_core_record(tmp_path)
    if mutation == "missing":
        record.pop("actual_core")
    elif mutation == "unexpected_actual":
        record["actual_core"] = "CTracer"
    elif mutation == "unjustified_slow":
        record.update(expected_core="PyTracer", actual_core="PyTracer")
    else:
        record["covered_units"] = 9838
    # When: actual-core admission re-derives the current source, floor and closed selection.
    # Then: neither a fake fallback nor self-asserted counts substitute for proof.
    with pytest.raises(CoverageError, match="COV001_PYTHON_CORE"):
        core.validate_record(record, SUITE, root=tmp_path)


def test_should_require_actual_core_when_retained_execution_receipt_is_loaded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the existing execution receipt schema with an actual-core command extension.
    argv = ["python", "-m", "coverage", "run"]
    commands: list[Mapping[str, object]] = [
        {"id": SUITE, "argv": argv, "expected_exit": 0},
        {"id": "verify"},
    ]
    fast = selected_core_record(tmp_path)
    observed = {"id": SUITE, "argv": argv, "observed_exit": 0, "python_coverage_core": fast}
    document = {
        "commands": [observed],
        "coverage_input_sha256": "a" * 64,
        "raw_coverage": {},
        "status": "passed",
    }
    path = tmp_path / "receipt.json"
    path.write_bytes(canonical_json_bytes(document))
    monkeypatch.setattr(coverage_observations, "_raw_binding", lambda *_args: {})
    # When: the policy-selected receipt loader retains the matching actual collector.
    _receipt, rows = coverage_observations.load_execution_observations(
        path,
        "a" * 64,
        commands,
        b"",
        coverage_observations.SupplementalExecutionEvidence(
            {}, python_core_required=True, repository_root=tmp_path
        ),
    )
    retained = rows[0]["python_coverage_core"]
    observed.pop("python_coverage_core")
    path.write_bytes(canonical_json_bytes(document))
    # Then: the core was retained, and its removal makes an otherwise successful receipt fail.
    assert retained == fast
    with pytest.raises(CoverageError, match="Python core record"):
        coverage_observations.load_execution_observations(
            path,
            "a" * 64,
            commands,
            b"",
            coverage_observations.SupplementalExecutionEvidence(
                {}, python_core_required=True, repository_root=tmp_path
            ),
        )


def test_should_require_core_proof_when_development_part_is_replayed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the activated successor and one complete selected Python collector command.
    fast = selected_core_record(tmp_path)
    argv = ["python", "-m", "coverage", "run"]
    monkeypatch.setattr(
        dependencies,
        "registered_part_commands",
        lambda *_args, **_kwargs: ({"id": SUITE, "argv": argv, "expected_exit": 0},),
    )
    observed = {"id": SUITE, "argv": argv, "observed_exit": 0, "python_coverage_core": fast}
    # When: the existing development-part denominator validates matching actual-core evidence.
    admitted = dependencies.require_part_commands(tmp_path, "python", [observed])
    observed.pop("python_coverage_core")
    # Then: the positive command is admitted, but omission cannot bypass the same rule.
    assert admitted == (SUITE,)
    with pytest.raises(CoverageError, match="Python core record"):
        dependencies.require_part_commands(tmp_path, "python", [observed])
