"""Row-evidence refusals: policy selectors, designated registry bytes, rows and declared bounds."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import rfc8785

from kamerton_canonical.data_type import immutable_float64_tensor
from kamerton_canonical.diagnostics import gradient_row_evidence as evidence
from kamerton_canonical.diagnostics import tolerance_calibration as calibration
from kamerton_canonical.diagnostics.tolerance_calibration import (
    GradientRowOperands,
    apply_gradient_row_check,
    resolve_calibrated_comparisons,
)
from kamerton_canonical.diagnostics.tolerance_calibration_records import (
    CalibratedComparisonDiagnostic,
    CalibratedRoleIdentity,
    calibrated_record_values,
)
from kamerton_canonical.diagnostics.tolerance_resolution import NoEvidence
from kamerton_canonical.errors import CanonicalReferenceError
from tests.diagnostics.calibration_test_support import (
    ROOT,
    SyntheticRowSpec,
    fp32_record,
    synthetic_row,
    synthetic_scope,
    write_calibration_checkout,
)
from tests.tolerance.gradient_row_evidence_test_support import (
    install_row_and_whole_checkout,
    install_verifier_fixture,
    parent_diagnostic,
    write_verifier_artifact,
)
from tests.tolerance.gradient_row_fixture_support import frozen_row_fixtures

_SELECTED = ["case", "1a", "bf16", "phase01", "graph", "input_projection.weight"]


@pytest.mark.parametrize(
    ("policy", "message"),
    [
        pytest.param({"decision_id": "TOL-002"}, "different law", id="foreign-decision"),
        pytest.param(
            {"decision_id": "TOL-001", "normative_value": {"scope": {"calibrated_inventory": []}}},
            "finite selected inventory",
            id="empty-selected-inventory",
        ),
        pytest.param(
            {
                "decision_id": "TOL-001",
                "normative_value": {"scope": {"calibrated_inventory": [[*_SELECTED[:2], "fp32"]]}},
            },
            "malformed selected identity",
            id="short-fp32-selected-identity",
        ),
        pytest.param(
            {
                "decision_id": "TOL-001",
                "normative_value": {"scope": {"calibrated_inventory": [_SELECTED, _SELECTED]}},
            },
            "selected identities are duplicated",
            id="duplicated-selected-identity",
        ),
    ],
)
def test_should_refuse_the_policy_when_its_law_or_selected_inventory_is_malformed(
    tmp_path: Path, policy: dict[str, Any], message: str
) -> None:
    # Given: a canonical TOL-001 file whose law or selected inventory is malformed.
    decision = tmp_path / "spec/decisions/TOL-001.json"
    decision.parent.mkdir(parents=True)
    decision.write_bytes(rfc8785.dumps(policy))
    # When: the comparison policy selector is read from that checkout.
    # Then: only the one finite, unique, BF16-selected TOL-001 inventory is admitted.
    with pytest.raises(CanonicalReferenceError, match=message):
        evidence.comparison_policy(tmp_path)


def test_should_select_no_row_law_when_the_stored_name_is_not_a_below_head_weight() -> None:
    # Given: the output head, which the row law never selects.
    # When: row evidence is resolved without any calibrated scope.
    resolved = evidence.resolve_gradient_row_evidence(None, "output_projection.weight_gradient")
    # Then: no row evidence is requested and the whole-tensor law alone remains responsible.
    assert resolved is None


def test_should_refuse_a_below_head_weight_when_no_calibrated_scope_is_supplied() -> None:
    # Given: a below-head weight gradient that the row law always applies to.
    # When: row evidence is resolved without the scope that names its case and phase.
    # Then: the missing scope is refused instead of silently skipping the row law.
    with pytest.raises(CanonicalReferenceError, match="scope is missing"):
        evidence.resolve_gradient_row_evidence(None, "input_projection.weight_gradient")


def _break_registry(document: dict[str, Any], fault: str) -> None:
    row = document["rows"][0]
    if fault == "foreign-registry-decision":
        document["decision_id"] = "TOL-002"
    elif fault == "empty-registry-rows":
        document["rows"] = []
    elif fault == "text-control-disposition":
        row["control_screen_met"] = "true"
    else:
        row["shape"] = [0, row["shape"][1]]


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        pytest.param("foreign-registry-decision", "policy identity differs", id="foreign-decision"),
        pytest.param("empty-registry-rows", "empty or malformed", id="empty-rows"),
        pytest.param("text-control-disposition", "must be explicit", id="text-control"),
        pytest.param("bad-shape", "positive 2D matrix", id="nonpositive-shape"),
    ],
)
def test_should_refuse_designated_row_evidence_when_its_registry_content_is_inconsistent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, message: str
) -> None:
    # Given: a designated row registry, re-authenticated after one inconsistent content change.
    fixture = frozen_row_fixtures()[0]
    scope, document = install_verifier_fixture(tmp_path, fixture, monkeypatch)
    _break_registry(document, fault)
    write_verifier_artifact(scope, document, monkeypatch)
    # When: the selected below-head weight resolves its row evidence.
    # Then: authenticated but inconsistent content is still refused with its own reason.
    with pytest.raises(CanonicalReferenceError, match=message):
        evidence.resolve_gradient_row_evidence(scope, fixture.identity[2])


def test_should_refuse_designated_row_evidence_when_its_registry_file_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a designated registry identity whose file was removed after designation.
    fixture = frozen_row_fixtures()[0]
    scope, _ = install_verifier_fixture(tmp_path, fixture, monkeypatch)
    (scope.source_root / evidence.GRADIENT_ROW_CALIBRATION_PATH).unlink()
    # When: the selected below-head weight resolves its row evidence.
    # Then: only a present regular file can supply the designated bytes.
    with pytest.raises(CanonicalReferenceError, match="must be a regular file"):
        evidence.resolve_gradient_row_evidence(scope, fixture.identity[2])


def test_should_refuse_row_composition_when_evaluated_rows_omit_authenticated_bounds() -> None:
    # Given: authenticated row evidence and an empty tuple of evaluated row outcomes.
    fixture = frozen_row_fixtures()[0]
    declared = evidence.GradientRowEvidence(
        shape=(fixture.center.shape[0], fixture.center.shape[1]),
        canonical_payload_sha256="a" * 64,
        center_payload_sha256="b" * 64,
        bounds=fixture.allowances,
    )
    # When: evaluated row outcomes are composed against the authenticated bounds.
    # Then: mismatched bound coverage is refused before any row result is composed.
    with pytest.raises(CanonicalReferenceError, match="coverage differs"):
        evidence.gradient_row_diagnostic(
            declared,
            rows=(),
            canonical_matches=True,
            diagnostic=parent_diagnostic(fixture, fixture.center),
        )


@pytest.mark.parametrize(
    ("positions", "message"),
    [
        pytest.param("bad", "no_row_verdict_positions is malformed", id="non-list-positions"),
        pytest.param(
            [{"scenario": "1a", "phase": "phase01"}],
            "position fields are incomplete or unknown",
            id="missing-position-field",
        ),
        pytest.param(
            [{"scenario": "1a", "phase": "phase01", "stored_name": ""}],
            "position fields must be nonempty strings",
            id="empty-position-string",
        ),
    ],
)
def test_should_refuse_malformed_no_row_verdict_positions_when_row_evidence_resolves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    positions: object,
    message: str,
) -> None:
    # Given: a checkout whose TOL-001 below_head_gradient_rows exclusion list is malformed.
    fixture = frozen_row_fixtures()[0]
    scope, _ = install_verifier_fixture(tmp_path, fixture, monkeypatch)
    policy_path = tmp_path / "spec/decisions/TOL-001.json"
    mutated = json.loads(policy_path.read_bytes())
    mutated["normative_value"]["below_head_gradient_rows"]["no_row_verdict_positions"] = positions
    policy_path.write_bytes(rfc8785.dumps(mutated))
    # When: row evidence validates the active exclusion list against the selected row.
    # Then: malformed exclusion entries fail closed instead of admitting or skipping rows.
    with pytest.raises(CanonicalReferenceError, match=message):
        evidence.resolve_gradient_row_evidence(scope, fixture.identity[2])


@pytest.mark.parametrize(
    ("mismatch", "message"),
    [
        pytest.param("canonical", "whole-matrix and row canonical payloads differ", id="canonical"),
        pytest.param("center", "whole-matrix and row centers differ", id="center"),
    ],
)
def test_should_refuse_row_composition_when_calibrated_parent_digests_differ(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mismatch: str,
    message: str,
) -> None:
    # Given: a calibrated parent diagnostic paired with row evidence carrying one differing SHA.
    fixture = next(
        item
        for item in frozen_row_fixtures()
        if item.identity == ("1a", "phase01", "blocks.00000001.up_projection.weight")
    )
    scope, role, _doc = install_row_and_whole_checkout(
        tmp_path, fixture, monkeypatch, asset_sha="d" * 64
    )
    resolved = evidence.resolve_gradient_row_evidence(scope, fixture.identity[2])
    assert resolved is not None
    canonical, _ = calibrated_record_values(fixture.canonical)
    center, _ = calibrated_record_values(fixture.center)
    diag = calibration.calibrated_tensor_diagnostic(role, (canonical, None), center)
    assert isinstance(diag, evidence.GradientRowComparisonDiagnostic)
    assert isinstance(diag.whole_tensor, CalibratedComparisonDiagnostic)
    mutated = (
        replace(resolved, canonical_payload_sha256="0" * 64)
        if mismatch == "canonical"
        else replace(resolved, center_payload_sha256="0" * 64)
    )
    # When: gradient_row_diagnostic composes the calibrated parent against mutated row evidence.
    # Then: the digest discrepancy fails closed instead of joining mismatched payloads.
    with pytest.raises(CanonicalReferenceError, match=message):
        evidence.gradient_row_diagnostic(
            mutated,
            rows=diag.row_comparisons,
            canonical_matches=True,
            diagnostic=diag.whole_tensor,
        )


def test_should_return_no_evidence_when_row_center_tensor_is_nonfinite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an installed row-evidence checkout and a non-finite float64 center operand.
    fixture = frozen_row_fixtures()[0]
    scope, _ = install_verifier_fixture(tmp_path, fixture, monkeypatch)
    canonical, _ = calibrated_record_values(fixture.canonical)
    center, _ = calibrated_record_values(fixture.center)
    nonfinite = center.copy()
    nonfinite.flat[0] = float("nan")
    # When: apply_gradient_row_check authenticates the non-finite center tensor.
    actual = apply_gradient_row_check(
        scope,
        fixture.identity[2],
        GradientRowOperands(
            canonical=canonical,
            center=immutable_float64_tensor(nonfinite),
            candidate=center,
        ),
        parent_diagnostic(fixture, fixture.center),
    )
    # Then: non-finite center bytes fail closed as NoEvidence instead of hashing invalid data.
    assert isinstance(actual, NoEvidence)
    assert actual.reason_id == "gradient_row_evidence_unavailable"
    assert "center payload identity differs" in actual.unresolved_requirement_ids[0]


def test_should_return_no_evidence_when_calibrated_comparison_ids_are_duplicated(
    tmp_path: Path,
) -> None:
    # Given: a synthetic calibration registry where two selected roles share one comparison_id.
    asset_sha = "e" * 64
    first_id: CalibratedRoleIdentity = (
        "adamw32_four_apply_v1",
        "2a",
        "bf16",
        "apply01",
        "graph",
        "blocks.00000000.up_projection.weight",
    )
    second_id: CalibratedRoleIdentity = (
        "adamw32_four_apply_v1",
        "2a",
        "bf16",
        "apply01",
        "graph",
        "blocks.00000000.up_projection.weight_gradient",
    )
    policy = copy.deepcopy(cast(dict[str, Any], evidence.comparison_policy(ROOT)))
    policy["normative_value"]["scope"]["calibrated_inventory"] = [list(first_id), list(second_id)]
    values = np.ones((2, 2), dtype=np.float32)
    shared_comparison = "blocks.00000000.up_projection.weight_gradient"
    rows = [
        synthetic_row(
            SyntheticRowSpec(
                identity=identity,
                comparison_id=shared_comparison,
                owning_asset_sha256=asset_sha,
                canonical=fp32_record(identity[5], values),
                center=fp32_record(identity[5], values),
                maximum_rms_error=1.0e-7,
                maximum_store_error=2.0e-7,
            )
        )
        for identity in (first_id, second_id)
    ]
    cal_doc = json.loads((ROOT / calibration.CALIBRATION_PATH).read_bytes())
    cal_doc["rows"] = rows
    data_dir = write_calibration_checkout(tmp_path, policy, cal_doc, {})
    scope = synthetic_scope(tmp_path, data_dir, ("2a", "bf16", "apply01"))
    # When: resolve_calibrated_comparisons looks up the duplicated comparison_id.
    actual = resolve_calibrated_comparisons(scope, (("graph", shared_comparison),), asset_sha)
    # Then: ambiguous comparison binding fails closed as NoEvidence.
    assert isinstance(actual, NoEvidence)
    assert actual.reason_id == "calibrated_asset_evidence_unavailable"
    assert "duplicated" in actual.unresolved_requirement_ids[0]
