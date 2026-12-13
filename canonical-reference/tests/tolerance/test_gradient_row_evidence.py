"""Real row-evidence admission and failure composition, without generation or backend execution."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Never, cast

import pytest

from kamerton_canonical.data_type import immutable_float64_tensor
from kamerton_canonical.diagnostics import gradient_row_evidence as evidence
from kamerton_canonical.diagnostics.tolerance_calibration import (
    GradientRowOperands,
    apply_gradient_row_check,
)
from kamerton_canonical.diagnostics.tolerance_calibration_records import (
    CalibratedToleranceScope,
    calibrated_record_values,
)
from kamerton_canonical.diagnostics.tolerance_numeric import compare_gradient_rows
from kamerton_canonical.diagnostics.tolerance_resolution import NoEvidence
from kamerton_canonical.errors import CanonicalReferenceError
from tests.tolerance.gradient_row_evidence_test_support import (
    install_verifier_fixture,
    parent_diagnostic,
    write_verifier_artifact,
)
from tests.tolerance.gradient_row_fixture_support import frozen_row_fixtures
from tests.tolerance_calibration.test_tolerance_scope_authentication import _scope

_CURRENT_POLICY_REVISION = 1
_LIVE_MATRIX_COUNT = 117
_LIVE_ROW_COUNT = 14_696
_CHECKED_FROZEN_FAULT_COUNT = 24
_EXCLUDED_FROZEN_FAULT_COUNT = 2
_LIVE_CENTER_MATCHED_FAULT_COUNT = 5
_CHECKED_WIDENED_ROWS = (
    ("2a", "apply03", "blocks.00000001.down_projection.weight", 25),
    ("2a", "apply03", "blocks.00000001.gate_projection.weight", 148),
    ("2b", "apply04", "blocks.00000001.up_projection.weight", 110),
    ("1b", "phase01", "blocks.00000001.gate_projection.weight", 38),
)


def test_should_read_current_finite_policy_when_selector_contract_is_validated() -> None:
    # Given: the current selected policy, with numerical laws owned by the actual decision.
    root = Path(__file__).resolve().parents[3]
    # When: the comparison consumer validates its semantic selector contract.
    policy = evidence.comparison_policy(root)
    # Then: exact finite membership remains selected without a duplicate source digest.
    assert policy["decision_id"] == "TOL-001"
    assert policy["revision"] == _CURRENT_POLICY_REVISION


def test_should_refuse_current_policy_when_json_representation_is_noncanonical(
    tmp_path: Path,
) -> None:
    # Given: current policy meaning in noncanonical JSON bytes.
    root = Path(__file__).resolve().parents[3]
    decision = tmp_path / "spec/decisions/TOL-001.json"
    decision.parent.mkdir(parents=True)
    decision.write_bytes((root / "spec/decisions/TOL-001.json").read_bytes() + b"\n")
    # When: the real policy reader receives the changed representation.
    # Then: canonical JSON remains mandatory despite unchanged policy meaning.
    with pytest.raises(CanonicalReferenceError, match="canonical"):
        evidence.comparison_policy(tmp_path)


def test_should_join_every_row_when_the_actual_artifact_and_parent_identity_authenticate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: Exact retained stores in a synthetic, explicitly designated row-validator artifact.
    fixture = frozen_row_fixtures()[0]
    scope, _ = install_verifier_fixture(tmp_path, fixture, monkeypatch)
    canonical, _ = calibrated_record_values(fixture.canonical)
    center, _ = calibrated_record_values(fixture.center)
    parent = parent_diagnostic(fixture, fixture.center)
    # When: The real reader authenticates bytes, profiles, formula and the C join before composing.
    actual = apply_gradient_row_check(
        scope,
        fixture.identity[2],
        GradientRowOperands(canonical=canonical, center=center, candidate=center),
        parent,
    )
    # Then: Every row and the complete original parent are retained, without installing calibration.
    assert type(actual) is evidence.GradientRowComparisonDiagnostic
    assert actual.passed and actual.whole_tensor == parent
    assert actual.discrimination_status == "controls_met"
    assert len(actual.row_comparisons) == len(fixture.allowances)


def test_should_refuse_missing_current_calibration_when_bf16_row_scope_is_selected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: A real temporary policy but no designated current-context reference collection.
    fixture = frozen_row_fixtures()[0]
    scope, _ = install_verifier_fixture(tmp_path, fixture, monkeypatch)
    monkeypatch.setattr(evidence, "GRADIENT_ROW_CALIBRATION_SHA256", None)
    canonical, _ = calibrated_record_values(fixture.canonical)
    center, _ = calibrated_record_values(fixture.center)
    # When: A correct-looking candidate reaches the required gradient comparison.
    actual = apply_gradient_row_check(
        scope,
        fixture.identity[2],
        GradientRowOperands(canonical=canonical, center=center, candidate=center),
        parent_diagnostic(fixture, fixture.center),
    )
    # Then: Missing actual calibration is no evidence, not an uncalibrated fallback or a pass.
    assert type(actual) is NoEvidence
    assert "not installed" in actual.unresolved_requirement_ids[0]


def test_should_skip_calibrated_row_lookup_when_numeric_mode_is_fp32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: FP32 numeric mode, distinct from FP32-stored gradients in a calibrated BF16 case.
    fixture = frozen_row_fixtures()[0]
    install_verifier_fixture(tmp_path, fixture, monkeypatch)
    scope = replace(_scope(fixture.identity[0], "fp32"), source_root=tmp_path)

    def unexpected_row_lookup(_scope: CalibratedToleranceScope, _name: str) -> Never:
        raise AssertionError("FP32-mode comparison requested calibrated row data")

    monkeypatch.setattr(evidence, "_row_selection", unexpected_row_lookup)
    # When: the actual selector sees this outside-extension mode, without any row dataset.
    actual = evidence.resolve_gradient_row_evidence(scope, fixture.identity[2])
    # Then: this selector returns no evidence and never reads a calibration row.
    assert actual is None


@pytest.mark.parametrize(
    "fault",
    ["hash", "duplicate", "formula", "profile", "unknown", "control", "phase"],
    ids=["changed-bytes", "duplicate", "formula", "profile", "unknown", "control", "phase"],
)
def test_should_refuse_row_calibration_when_authentication_or_semantic_obligations_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    # Given: One otherwise valid artifact with one independent integrity or evidence defect.
    fixture = frozen_row_fixtures()[0]
    scope, document = install_verifier_fixture(tmp_path, fixture, monkeypatch)
    canonical, _ = calibrated_record_values(fixture.canonical)
    center, _ = calibrated_record_values(fixture.center)
    parent = parent_diagnostic(fixture, fixture.center)
    operands = GradientRowOperands(canonical=canonical, center=center, candidate=center)
    assert (
        type(apply_gradient_row_check(scope, fixture.identity[2], operands, parent))
        is evidence.GradientRowComparisonDiagnostic
    )
    row = document["rows"][0]
    if fault == "duplicate":
        document["rows"].append(json.loads(json.dumps(row)))
    elif fault == "formula":
        row["row_bounds"]["limit"][0] = 1.0
    elif fault == "profile":
        del row["profile_payload_sha256s"]["F"]
    elif fault == "unknown":
        row["unknown"] = True
    elif fault == "control":
        row["control_screen_met"] = False
    elif fault == "phase":
        row["identity"][3] = "foreign_phase"
    else:
        path = scope.source_root / evidence.GRADIENT_ROW_CALIBRATION_PATH
        path.write_bytes(path.read_bytes() + b" ")
    if fault != "hash":
        write_verifier_artifact(scope, document, monkeypatch)
    # When: The real validator checks the designated bytes and all selected evidence obligations.
    actual = apply_gradient_row_check(scope, fixture.identity[2], operands, parent)
    # Then: Neither supplied status nor a newly designated malformed artifact replaces validation.
    assert type(actual) is NoEvidence


def test_should_refuse_changed_canonical_store_when_valid_row_calibration_is_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: Genuine operands and one independently altered C store.
    fixture = frozen_row_fixtures()[0]
    scope, _ = install_verifier_fixture(tmp_path, fixture, monkeypatch)
    canonical, _ = calibrated_record_values(fixture.canonical)
    changed = immutable_float64_tensor(canonical + 1.0)
    center, _ = calibrated_record_values(fixture.center)
    # When: Row admission authenticates the candidate's separately supplied canonical store.
    actual = apply_gradient_row_check(
        scope,
        fixture.identity[2],
        GradientRowOperands(canonical=changed, center=center, candidate=center),
        parent_diagnostic(fixture, fixture.center),
    )
    # Then: Numerical closeness cannot rescue the failed exact C identity join.
    assert type(actual) is NoEvidence
    assert "canonical payload" in actual.unresolved_requirement_ids[0]


@pytest.mark.parametrize(
    "name",
    ["blocks.00000001.down_projection.weight", "blocks.00000001.gate_projection.weight"],
    ids=["only-1a-phase01-B1-down", "only-1a-phase01-B1-gate"],
)
def test_should_emit_no_row_verdict_and_preserve_whole_matrix_when_position_is_excluded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    # Given: One policy-excluded 1a/phase01 position with control_screen_met=False.
    fixture = next(row for row in frozen_row_fixtures() if row.identity == ("1a", "phase01", name))
    scope, _ = install_verifier_fixture(tmp_path, fixture, monkeypatch, controls_met=False)
    canonical, _ = calibrated_record_values(fixture.canonical)
    center, _ = calibrated_record_values(fixture.center)
    candidate, _ = calibrated_record_values(fixture.candidate)
    passing_parent = parent_diagnostic(fixture, fixture.center)
    failing_parent = replace(passing_parent, passed=False, failure_reason_ids=("normwise_limit",))
    operands = GradientRowOperands(canonical=canonical, center=center, candidate=candidate)
    # When: The row check runs on both a passing and failing whole-matrix diagnostic.
    resolved = evidence.resolve_gradient_row_evidence(scope, name)
    actual_pass = apply_gradient_row_check(scope, name, operands, passing_parent)
    actual_fail = apply_gradient_row_check(scope, name, operands, failing_parent)
    # Then: No per-row verdict is emitted, and the whole-matrix diagnostic stands unchanged.
    assert resolved is None
    assert actual_pass is passing_parent
    assert actual_fail is failing_parent
    assert not isinstance(actual_pass, evidence.GradientRowComparisonDiagnostic)


@pytest.mark.parametrize(
    "name",
    ["blocks.00000001.down_projection.weight", "blocks.00000001.gate_projection.weight"],
    ids=["contradiction-1a-phase01-B1-down", "contradiction-1a-phase01-B1-gate"],
)
def test_should_refuse_excluded_position_when_artifact_claims_controls_met(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    # Given: A policy-excluded 1a/phase01 position claiming control_screen_met=True.
    fixture = next(row for row in frozen_row_fixtures() if row.identity == ("1a", "phase01", name))
    scope, _ = install_verifier_fixture(tmp_path, fixture, monkeypatch, controls_met=True)
    canonical, _ = calibrated_record_values(fixture.canonical)
    center, _ = calibrated_record_values(fixture.center)
    operands = GradientRowOperands(canonical=canonical, center=center, candidate=center)
    # When: Row admission validates the artifact against the active TOL-001 exclusion list.
    actual = apply_gradient_row_check(
        scope, name, operands, parent_diagnostic(fixture, fixture.center)
    )
    # Then: Policy/artifact contradiction fails closed as NoEvidence.
    assert type(actual) is NoEvidence
    assert "contradicts policy" in actual.unresolved_requirement_ids[0]


def test_should_cache_no_row_verdict_positions_by_policy_bytes_when_resolving_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a checkout with a valid TOL-001 policy and a spy around position parsing.
    fixture = frozen_row_fixtures()[0]
    scope, _ = install_verifier_fixture(tmp_path, fixture, monkeypatch)
    evidence._parsed_no_row_verdict_positions.cache_clear()
    parse_calls = 0
    original = evidence._no_row_verdict_positions

    def counting_parse(policy: Mapping[str, object]) -> frozenset[tuple[str, str, str]]:
        nonlocal parse_calls
        parse_calls += 1
        return original(policy)

    monkeypatch.setattr(evidence, "_no_row_verdict_positions", counting_parse)
    # When: row evidence is resolved twice against unchanged TOL-001.json bytes.
    first = evidence.resolve_gradient_row_evidence(scope, fixture.identity[2])
    second = evidence.resolve_gradient_row_evidence(scope, fixture.identity[2])
    # Then: both resolutions return the same evidence while parsing the exclusion list once.
    assert first is not None and first == second
    assert parse_calls == 1


def test_should_reject_all_row_checked_frozen_faults_when_live_calibration_applies() -> None:
    # Given: the live authenticated gradient-row registry and the 26 immutable frozen faults.
    root = Path(__file__).resolve().parents[3]
    assert evidence.GRADIENT_ROW_CALIBRATION_SHA256 is not None
    payload = evidence._authenticated(
        root / evidence.GRADIENT_ROW_CALIBRATION_PATH, evidence.GRADIENT_ROW_CALIBRATION_SHA256
    )
    registry = evidence._parsed_row_registry(payload)
    total_rows = sum(int(cast(list[int], row["shape"])[0]) for _, row in registry.rows)
    # When: every frozen fixture resolves against live bounds without modifying fixtures.
    checked_resolved = 0
    matched_center_rejected = 0
    excluded_count = 0
    for fixture in frozen_row_fixtures():
        roster_id, phase_id, stored_name = fixture.identity
        scope = replace(_scope(roster_id, "bf16"), phase_id=phase_id, source_root=root)
        resolved = evidence.resolve_gradient_row_evidence(scope, stored_name)
        if fixture.expected == "known_failure":
            assert resolved is None
            excluded_count += 1
            continue
        assert resolved is not None
        checked_resolved += 1
        if hashlib.sha256(fixture.center.payload).hexdigest() == resolved.center_payload_sha256:
            center, _ = calibrated_record_values(fixture.center)
            candidate, _ = calibrated_record_values(fixture.candidate)
            rows = compare_gradient_rows(center, candidate, resolved.bounds)
            assert not all(row.passed for row in rows), fixture.fixture_id
            matched_center_rejected += 1
            if fixture.identity == ("1a", "phase01", "blocks.00000001.up_projection.weight"):
                assert resolved.bounds[169].limit == fixture.allowances[169].limit
    for roster_id, phase_id, stored_name, row_index in _CHECKED_WIDENED_ROWS:
        scope = replace(_scope(roster_id, "bf16"), phase_id=phase_id, source_root=root)
        resolved = evidence.resolve_gradient_row_evidence(scope, stored_name)
        assert resolved is not None
        row_bound = resolved.bounds[row_index]
        assert row_bound.limit > row_bound.storage_floor
    # Then: all 117 matrices / 14,696 rows are covered, 2 stay excluded, and widened rows resolve.
    assert len(registry.rows) == _LIVE_MATRIX_COUNT
    assert total_rows == _LIVE_ROW_COUNT
    assert checked_resolved == _CHECKED_FROZEN_FAULT_COUNT
    assert matched_center_rejected == _LIVE_CENTER_MATCHED_FAULT_COUNT
    assert excluded_count == _EXCLUDED_FROZEN_FAULT_COUNT
