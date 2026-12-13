"""Calibrated-role refusals: registry/inventory joins, role records and stored comparison inputs."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import rfc8785

from kamerton_canonical.diagnostics import tolerance_calibration as calibration
from kamerton_canonical.diagnostics.tolerance_calibration_records import (
    CalibratedRoleTolerance,
    calibrated_record_values,
    canonical_stored_record,
)
from kamerton_canonical.diagnostics.tolerance_contract import _parse_tolerance_json_integer
from kamerton_canonical.diagnostics.tolerance_numeric import numeric_comparison_diagnostic
from kamerton_canonical.diagnostics.tolerance_resolution import NoEvidence
from kamerton_canonical.errors import CanonicalReferenceError
from tests.tolerance_calibration.test_tolerance_calibration import (
    current_canonical_records,
    current_role,
    current_rows,
    current_scope,
    row_identity,
)

_ROOT = Path(__file__).resolve().parents[3]


def _met_row(
    check_type: str, *, shared_center: bool, require_bf16_count: bool = False
) -> dict[str, object]:
    return next(
        row
        for row in current_rows()
        if row["control_screen_met"]
        and row.get("check_type") == check_type
        and (row.get("center_tensorpack") is None) is shared_center
        and (not require_bf16_count or row.get("bf16_count") is not None)
    )


def _registry_with(root: Path, change: str, target: dict[str, object]) -> None:
    """Copy the selector and registry into a checkout with one deliberate registry change."""
    (root / "spec/decisions").mkdir(parents=True)
    shutil.copyfile(_ROOT / "spec/decisions/TOL-001.json", root / "spec/decisions/TOL-001.json")
    raw = (_ROOT / calibration.CALIBRATION_PATH).read_bytes()
    document = cast(dict[str, Any], json.loads(raw, parse_int=_parse_tolerance_json_integer))
    rows = cast(list[dict[str, Any]], document["rows"])
    index = next(number for number, row in enumerate(rows) if row["identity"] == target["identity"])
    if change == "dropped-other-row":
        del rows[index - 1 if index else index + 1]
    elif change == "renamed-canonical":
        rows[index]["canonical"]["name"] = "blocks.00000000.residual_stream"
    elif change == "unknown-check-type":
        rows[index]["check_type"] = "triangle"
    elif change == "inconsistent-bf16-count":
        rows[index]["bf16_count"]["empirical_permitted_count"] += 1
    else:
        rows[index]["disclosure"] = 5
    path = root / calibration.CALIBRATION_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes(rfc8785.dumps(document))
    # The checkout is repository-shaped: answer_directory refuses a store that does not exist.
    (root / "docs/evidence/goldens/tolerance-calibration").mkdir(parents=True)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        pytest.param("dropped-other-row", "inventory identity differs", id="dropped-row"),
        pytest.param("renamed-canonical", "center role identity differs", id="renamed-canonical"),
        pytest.param("unknown-check-type", "check type differs", id="unknown-check-type"),
        pytest.param("numeric-disclosure", "disclosure differs", id="numeric-disclosure"),
        pytest.param("inconsistent-bf16-count", "fixed-profile formula", id="bf16-count-formula"),
    ],
)
def test_should_refuse_a_role_when_the_registry_disagrees_with_its_selector_or_store(
    tmp_path: Path, change: str, message: str
) -> None:
    # Given: a checkout whose canonical registry differs from the selector in one row field.
    row = _met_row(
        "rms", shared_center=True, require_bf16_count=change == "inconsistent-bf16-count"
    )
    _registry_with(tmp_path, change, row)
    identity = row_identity(row)
    # When: the calibrated role is resolved from that checkout.
    result = calibration.resolve_calibrated_role(
        current_scope(identity, tmp_path),
        identity[4],
        identity[5],
        cast(str, row["owning_asset_sha256"]),
    )
    # Then: the inconsistent registry is no evidence, never a substituted or analytic role.
    assert isinstance(result, NoEvidence)
    assert result.reason_id == "calibrated_asset_evidence_unavailable"
    assert message in result.unresolved_requirement_ids[0]


def test_should_refuse_comparison_routing_when_the_registry_lacks_a_selected_row(
    tmp_path: Path,
) -> None:
    # Given: a checkout whose registry drops a row the selector still lists.
    row = _met_row("rms", shared_center=True)
    _registry_with(tmp_path, "dropped-other-row", row)
    identity = row_identity(row)
    # When: comparison routing binds the selected role's comparison ID in that checkout.
    result = calibration.resolve_calibrated_comparisons(
        current_scope(identity, tmp_path),
        ((identity[4], cast(str, row["comparison_id"])),),
        cast(str, row["owning_asset_sha256"]),
    )
    # Then: routing refuses the whole phase instead of routing a partial inventory.
    assert isinstance(result, NoEvidence)
    assert "inventory identity differs" in result.unresolved_requirement_ids[0]


def test_should_keep_the_analytic_law_when_a_comparison_has_no_registry_row() -> None:
    # Given: a selected calibrated role beside a comparison ID that has no registry row.
    row = _met_row("rms", shared_center=True)
    role = current_role(row)
    roles = ((role.identity[4], role.comparison_id), (role.identity[4], "unregistered_comparison"))
    # When: comparison routing binds both requested IDs for the phase.
    result = calibration.resolve_calibrated_comparisons(role.scope, roles, role.owning_asset_sha256)
    # Then: only the registered role is calibrated; the other keeps the analytic law.
    assert not isinstance(result, NoEvidence)
    assert result[role.comparison_id] == role
    assert result["unregistered_comparison"] is None


@pytest.mark.parametrize(
    "forgery",
    [
        pytest.param("foreign-record", id="foreign-role-record"),
        pytest.param("empty-identity", id="role-without-identity"),
    ],
)
def test_should_refuse_comparison_when_the_role_is_not_an_authenticated_record(
    forgery: str,
) -> None:
    # Given: a foreign object, or a genuine role whose identity can no longer be resolved.
    role = current_role(_met_row("rms", shared_center=True))
    forged = object() if forgery == "foreign-record" else replace(role, identity=cast(Any, ()))
    values, codes = calibrated_record_values(current_canonical_records()[role.identity])
    # When: the calibrated judge re-authenticates the role at comparison entry.
    result = calibration.calibrated_tensor_diagnostic(
        cast(CalibratedRoleTolerance, forged), (values, codes), values, candidate_bf16_codes=codes
    )
    # Then: no unauthenticated record can supply calibrated bounds.
    assert isinstance(result, NoEvidence)
    assert result.reason_id == "calibrated_role_record_identity"


def test_should_refuse_comparison_when_the_canonical_input_is_not_a_value_code_pair() -> None:
    # Given: a genuine FP32 role whose canonical input arrives as a list instead of a pair.
    role = current_role(_met_row("rms", shared_center=False))
    values, codes = calibrated_record_values(current_canonical_records()[role.identity])
    # When: the calibrated judge admits its canonical input.
    result = calibration.calibrated_tensor_diagnostic(role, cast(Any, [values, codes]), values)
    # Then: the malformed input contract is refused before any store is authenticated.
    assert isinstance(result, NoEvidence)
    assert result.reason_id == "calibrated_canonical_store_identity"


def test_should_refuse_comparison_when_the_candidate_is_not_a_binary64_store() -> None:
    # Given: a genuine FP32 role and a candidate supplied as binary32 values.
    role = current_role(_met_row("rms", shared_center=False))
    values, codes = calibrated_record_values(current_canonical_records()[role.identity])
    # When: the calibrated judge checks the candidate store contract.
    result = calibration.calibrated_tensor_diagnostic(
        role, (values, codes), cast(Any, values.astype(np.float32))
    )
    # Then: the candidate is refused instead of being converted.
    assert isinstance(result, NoEvidence)
    assert result.reason_id == "calibrated_candidate_store_contract"


def test_should_fail_an_exact_cohort_role_when_one_product_word_differs() -> None:
    # Given: a genuine exact-cohort role and a candidate one binary32 step from its center.
    role = current_role(_met_row("cohort", shared_center=True))
    values, codes = calibrated_record_values(current_canonical_records()[role.identity])
    words = np.array(values, dtype=np.float32)
    words.flat[0] = np.nextafter(words.flat[0], np.float32(np.inf))
    candidate = words.astype(np.float64)
    # When: the calibrated judge applies its exact cohort law after the RMS comparison.
    result = calibration.calibrated_tensor_diagnostic(role, (values, codes), candidate)
    # Then: a changed product word fails even where the RMS comparison alone would not.
    assert not isinstance(result, NoEvidence)
    assert not result.passed
    assert result.failure_reason_ids[-1] == "exact_cohort_product"


def test_should_keep_the_whole_tensor_result_when_no_row_law_selects_the_role() -> None:
    # Given: the output head, which has no row evidence, and its whole-tensor diagnostic.
    center = np.zeros((2, 2), dtype=np.float64)
    diagnostic = numeric_comparison_diagnostic(
        comparison_id="output_projection",
        golden=center,
        candidate=center,
        absolute_limit=0.0,
        relative_accumulation_limit=None,
    )
    # When: the row check is applied without any calibrated scope.
    result = calibration.apply_gradient_row_check(
        None,
        "output_projection.weight",
        calibration.GradientRowOperands(canonical=center, center=center, candidate=center),
        diagnostic,
    )
    # Then: the whole-tensor diagnostic is returned unchanged.
    assert result is diagnostic


@pytest.mark.parametrize(
    ("field", "message"),
    [
        pytest.param("source_root", "scope context is invalid", id="text-source-root"),
        pytest.param("case_manifest_sha256", "manifest identity differs", id="foreign-manifest"),
    ],
)
def test_should_refuse_a_calibrated_scope_when_its_root_or_manifest_identity_differs(
    field: str, message: str
) -> None:
    # Given: a genuine case scope with its root as text or a foreign manifest digest.
    genuine = current_scope(row_identity(_met_row("rms", shared_center=True)))
    changed: dict[str, Any] = (
        {"source_root": str(genuine.source_root)}
        if field == "source_root"
        else {"case_manifest_sha256": "0" * 64}
    )
    # When: the immutable scope is rebuilt with that one changed transport label.
    # Then: the scope refuses before any judge can read calibration through it.
    with pytest.raises(CanonicalReferenceError, match=message):
        replace(genuine, **changed)


def test_should_refuse_a_canonical_fp32_store_when_bf16_codes_accompany_it() -> None:
    # Given: a genuine FP32 canonical store and a BF16 code tensor of the same shape.
    role = current_role(_met_row("rms", shared_center=False))
    values, _ = calibrated_record_values(current_canonical_records()[role.identity])
    codes = np.zeros(values.shape, dtype=np.uint16)
    # When: the caller's canonical input is authenticated at its stored-word boundary.
    # Then: an FP32 store never accepts BF16 words as its identity.
    with pytest.raises(CanonicalReferenceError, match="FP32 store has BF16 codes"):
        canonical_stored_record(role.canonical, values, codes)
