"""End-to-end and fail-closed refusal proofs for compact columnar gradient-row bounds."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from kamerton_canonical.data_type import immutable_float64_tensor
from kamerton_canonical.diagnostics import gradient_row_evidence as row_evidence
from kamerton_canonical.diagnostics import tolerance_calibration as calibration
from kamerton_canonical.diagnostics.gradient_row_evidence import (
    GradientRowComparisonDiagnostic,
    GradientRowEvidence,
)
from kamerton_canonical.diagnostics.tolerance_calibration import GradientRowOperands
from kamerton_canonical.diagnostics.tolerance_calibration_records import (
    CalibratedComparisonDiagnostic,
    CalibratedToleranceScope,
    calibrated_record_values,
)
from kamerton_canonical.diagnostics.tolerance_resolution import NoEvidence
from tests.tolerance.gradient_row_evidence_test_support import (
    install_row_and_whole_checkout,
    write_verifier_artifact,
)
from tests.tolerance.gradient_row_fixture_support import frozen_row_fixtures

_ASSET_SHA = "c" * 64


def _write_raw_artifact(
    scope: CalibratedToleranceScope,
    raw: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = scope.source_root / row_evidence.GRADIENT_ROW_CALIBRATION_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    monkeypatch.setattr(
        row_evidence,
        "GRADIENT_ROW_CALIBRATION_SHA256",
        hashlib.sha256(raw).hexdigest(),
    )


def test_should_reject_single_row_fault_and_pass_witnesses_when_row_bounds_are_installed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a compact columnar gradient-row artifact wired into calibrated_tensor_diagnostic.
    fixture = next(
        item
        for item in frozen_row_fixtures()
        if item.identity == ("1a", "phase01", "blocks.00000001.up_projection.weight")
    )
    scope, role, _doc = install_row_and_whole_checkout(
        tmp_path, fixture, monkeypatch, asset_sha=_ASSET_SHA
    )
    evidence = row_evidence.resolve_gradient_row_evidence(scope, fixture.identity[2])
    assert isinstance(evidence, GradientRowEvidence)
    canonical_values, _ = calibrated_record_values(fixture.canonical)
    center_values, _ = calibrated_record_values(fixture.center)
    candidate_values, _ = calibrated_record_values(fixture.candidate)
    profile_arrays = tuple(calibrated_record_values(item)[0] for item in fixture.profiles)
    # When: the planted single-row fault and valid C/H1/A/P/F stores are judged end-to-end.
    fault_result = calibration.calibrated_tensor_diagnostic(
        role, (canonical_values, None), candidate_values
    )
    valid_results = [
        calibration.calibrated_tensor_diagnostic(role, (canonical_values, None), tensor)
        for tensor in (canonical_values, center_values, *profile_arrays)
    ]
    # Then: compact row bounds reject the single-row fault while whole-matrix alone passed,
    # and pass every lawful witness with full per-row diagnostics.
    assert isinstance(fault_result, GradientRowComparisonDiagnostic)
    assert not fault_result.passed
    assert fault_result.whole_tensor.passed
    assert fault_result.discrimination_status == "controls_met"
    assert "below_head_gradient_row" in fault_result.failure_reason_ids
    assert any(not row.passed for row in fault_result.row_comparisons)
    for result in valid_results:
        assert isinstance(result, GradientRowComparisonDiagnostic)
        assert result.passed
        assert len(result.row_comparisons) == len(fixture.allowances)


def _mutate_row_document(document: dict[str, Any], fault: str) -> None:
    row = document["rows"][0]
    row_overrides: dict[str, tuple[str, object]] = {
        "canonical_sha": ("canonical_payload_sha256", "0" * 64),
        "center_sha": ("center_payload_sha256", "0" * 64),
        "bad_sha256": ("canonical_payload_sha256", "not-a-sha256"),
        "bad_identity": ("identity", ["only-one-part"]),
        "extra_field": ("extra", 1),
        "unwaived_control": ("control_screen_met", False),
        "scenario": ("scenario", "1b"),
    }
    if fault == "schema":
        document["schema"] = "kamerton:gradient_row_calibration:9.9"
    elif fault == "extra_top_key":
        document["unexpected"] = 1
    elif fault == "bad_decision_id":
        document["decision_id"] = 123
    elif fault == "bad_bounds_keys":
        row["row_bounds"]["unexpected"] = 1
    elif fault == "bad_element_count":
        row["row_bounds"]["element_count"] = row["shape"][1] + 1
    elif fault == "bad_column_len":
        row["row_bounds"]["limit"] = row["row_bounds"]["limit"][:-1]
    elif fault == "bad_column_type":
        row["row_bounds"]["limit"][0] = "not-numeric"
    elif fault == "bad_column_negative":
        row["row_bounds"]["limit"][0] = -1.0
    elif fault in ("limit", "reference_rms"):
        row["row_bounds"][fault][0] = 1.0
    else:
        key, value = row_overrides[fault]
        row[key] = value


@pytest.mark.parametrize(
    ("fault", "expected_fragment"),
    (
        pytest.param("hash", "identity differs", id="tampered-bytes"),
        pytest.param("invalid_json", "valid finite JSON", id="invalid-json"),
        pytest.param("noncanonical", "canonical JSON", id="noncanonical-json"),
        pytest.param("extra_top_key", "policy identity differs", id="extra-top-key"),
        pytest.param("bad_decision_id", "empty or malformed", id="non-string-decision-id"),
        pytest.param("schema", "schema differs", id="wrong-schema"),
        pytest.param("bad_identity", "identity is malformed", id="malformed-row-identity"),
        pytest.param("bad_sha256", "digest is malformed", id="malformed-sha256"),
        pytest.param("bad_bounds_keys", "row bounds fields differ", id="extra-row-bounds-key"),
        pytest.param("bad_element_count", "element count differs", id="wrong-element-count"),
        pytest.param("bad_column_len", "column coverage differs", id="short-column"),
        pytest.param("bad_column_type", "must be numeric", id="non-numeric-column"),
        pytest.param("bad_column_negative", "finite and nonnegative", id="negative-column"),
        pytest.param("canonical_sha", "canonical payload", id="wrong-canonical-sha"),
        pytest.param("center_sha", "center payload", id="wrong-center-sha"),
        pytest.param("limit", "fixed formula", id="tampered-row-limit"),
        pytest.param("reference_rms", "fixed formula", id="tampered-reference-rms"),
        pytest.param("extra_field", "incomplete or unknown", id="unknown-row-field"),
        pytest.param("unwaived_control", "controls do not reject", id="unwaived-control-false"),
        pytest.param("scenario", "scenario identity", id="wrong-scenario"),
    ),
)
def test_should_refuse_row_artifact_when_any_binding_or_formula_is_tampered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
    expected_fragment: str,
) -> None:
    # Given: a valid compact row checkout with one independent integrity or formula mutation.
    fixture = next(
        item
        for item in frozen_row_fixtures()
        if item.identity == ("1a", "phase01", "blocks.00000001.up_projection.weight")
    )
    scope, role, original_doc = install_row_and_whole_checkout(
        tmp_path, fixture, monkeypatch, asset_sha=_ASSET_SHA
    )
    canonical_values, _ = calibrated_record_values(fixture.canonical)
    center_values, _ = calibrated_record_values(fixture.center)
    mutated = copy.deepcopy(original_doc)
    if fault == "hash":
        path = scope.source_root / row_evidence.GRADIENT_ROW_CALIBRATION_PATH
        path.write_bytes(path.read_bytes() + b" ")
    elif fault == "invalid_json":
        _write_raw_artifact(scope, b"{not-json", monkeypatch)
    elif fault == "noncanonical":
        _write_raw_artifact(scope, json.dumps(mutated, indent=2).encode("utf-8"), monkeypatch)
    else:
        _mutate_row_document(mutated, fault)
        write_verifier_artifact(scope, mutated, monkeypatch)
    # When: the calibrated judge evaluates a valid candidate under the tampered row file.
    result = calibration.calibrated_tensor_diagnostic(role, (canonical_values, None), center_values)
    # Then: every integrity, schema, formula, or waiver fault fails closed as NoEvidence.
    assert isinstance(result, NoEvidence)
    assert result.reason_id == "gradient_row_evidence_unavailable"
    assert expected_fragment in result.unresolved_requirement_ids[0]


def test_should_refuse_wrong_center_when_row_bounds_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a row-checked 1a/phase01 below-head matrix encoded in compact columnar bounds.
    fixture = next(
        item
        for item in frozen_row_fixtures()
        if item.identity == ("1a", "phase01", "blocks.00000001.up_projection.weight")
    )
    scope, role, _doc = install_row_and_whole_checkout(
        tmp_path, fixture, monkeypatch, asset_sha=_ASSET_SHA
    )
    canonical_values, _ = calibrated_record_values(fixture.canonical)
    center_values, _ = calibrated_record_values(fixture.center)
    altered_center = immutable_float64_tensor(center_values + 1.0)
    # When: invoked with a tampered center tensor on the row-checked matrix.
    base_diag = calibration.calibrated_tensor_diagnostic(
        role, (canonical_values, None), center_values
    )
    assert isinstance(base_diag, GradientRowComparisonDiagnostic)
    wrong_center = calibration.apply_gradient_row_check(
        scope,
        fixture.identity[2],
        GradientRowOperands(
            canonical=canonical_values, center=altered_center, candidate=center_values
        ),
        base_diag.whole_tensor,
    )
    # Then: a mismatched center tensor fails closed as NoEvidence.
    assert isinstance(wrong_center, NoEvidence)
    assert "center payload identity differs" in wrong_center.unresolved_requirement_ids[0]


@pytest.mark.parametrize(
    "stored_name",
    ("blocks.00000001.down_projection.weight", "blocks.00000001.gate_projection.weight"),
    ids=("excluded-1a-phase01-B1-down", "excluded-1a-phase01-B1-gate"),
)
def test_should_keep_whole_matrix_verdict_without_row_verdict_when_position_is_excluded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stored_name: str,
) -> None:
    # Given: an excluded 1a/phase01 below-head matrix with control_screen_met=False.
    fixture = next(
        item for item in frozen_row_fixtures() if item.identity == ("1a", "phase01", stored_name)
    )
    _scope, role, _doc = install_row_and_whole_checkout(
        tmp_path, fixture, monkeypatch, asset_sha=_ASSET_SHA, controls_met=False
    )
    canonical_values, _ = calibrated_record_values(fixture.canonical)
    center_values, _ = calibrated_record_values(fixture.center)
    doubled_values = immutable_float64_tensor(center_values * 2.0)
    # When: both a valid candidate and a doubled whole-matrix fault are evaluated end-to-end.
    valid_diag = calibration.calibrated_tensor_diagnostic(
        role, (canonical_values, None), center_values
    )
    wrong_diag = calibration.calibrated_tensor_diagnostic(
        role, (canonical_values, None), doubled_values
    )
    # Then: no row verdict is emitted, while the whole-matrix verdict passes valid stores
    # and rejects wrong answers under both normwise and elementwise bounds.
    assert type(valid_diag) is CalibratedComparisonDiagnostic
    assert valid_diag.passed
    assert type(wrong_diag) is CalibratedComparisonDiagnostic
    assert not wrong_diag.passed
    assert "normwise_limit" in wrong_diag.failure_reason_ids
    assert "elementwise_limit" in wrong_diag.failure_reason_ids
