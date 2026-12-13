"""Exact failed-control selectors refuse qualification without changing numerical predicates."""

import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785

from kamerton_canonical.diagnostics import gradient_row_evidence as evidence
from kamerton_canonical.diagnostics import tolerance_calibration as calibration
from kamerton_canonical.diagnostics.elementary_envelope import canonical_elementary_envelope_catalog
from kamerton_canonical.diagnostics.tolerance_calibration_records import CalibratedRoleIdentity
from kamerton_canonical.diagnostics.tolerance_comparison_identity import calibrated_comparison_id
from kamerton_canonical.diagnostics.tolerance_numeric import (
    ComparisonNoEvidence,
    NumericComparisonDiagnostic,
)
from kamerton_canonical.diagnostics.tolerance_resolution import NoEvidence
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    compare_optimizer_apply_roles,
)
from tests.optimizer_tolerance.test_optimizer_tolerance_comparison import _compare, _context
from tests.tolerance_calibration.test_tolerance_scope_authentication import _scope

_ROOT = Path(__file__).resolve().parents[3]
_ASSET_DIGEST = "a" * 64


def _inventory() -> tuple[CalibratedRoleIdentity, ...]:
    policy = cast(dict[str, Any], evidence.comparison_policy(_ROOT))
    return tuple(
        cast(CalibratedRoleIdentity, tuple(row))
        for row in policy["normative_value"]["scope"]["not_checked_inventory"]
    )


def test_should_report_not_checked_when_every_exact_failed_control_identity_is_selected() -> None:
    # Given: an actual authenticated case/phase and the protected failed-control inventory.
    for identity in _inventory():
        case, roster, mode, phase, family, name = identity
        scope = replace(_scope(roster, mode), phase_id=phase)
        assert scope.case_id == case
        comparison = calibrated_comparison_id(family, name)
        # When: either existing stored-role or comparison-ID resolver selects the same identity.
        direct = calibration.resolve_calibrated_role(scope, family, name, _ASSET_DIGEST)
        compared = calibration.resolve_calibrated_comparisons(
            scope, ((family, comparison),), _ASSET_DIGEST
        )
        # Then: a listed wrong-answer control cannot qualify as numerical PASS.
        for result in (direct, compared):
            assert type(result) is NoEvidence, identity
            assert result.status == "no_evidence", identity
            assert result.reason_id == "wrong_answer_control_not_rejected", identity
            assert result.unresolved_requirement_ids == identity


@pytest.mark.parametrize(
    "roster,phase,family,name",
    [
        pytest.param(
            "1-adv", "apply01", "masters", "input_projection.weight", id="rejecting-master"
        ),
        pytest.param("2a", "apply02", "masters", "output_projection.weight", id="other-phase"),
        pytest.param(
            "2a", "apply01", "moments", "output_projection.weight.first_moment", id="moment"
        ),
        pytest.param("2a", "apply01", "cohort", "optimizer_state.first_beta_product", id="cohort"),
    ],
)
def test_should_keep_analytic_resolution_when_fp32_identity_is_not_listed(
    roster: str, phase: str, family: str, name: str
) -> None:
    # Given: FP32 roles outside the exact inventory, including an unlisted master role.
    scope = replace(_scope(roster, "fp32"), phase_id=phase)
    comparison = calibrated_comparison_id(family, name)
    # When: both selectors receive this unlisted identity rather than merely the same dtype.
    direct = calibration.resolve_calibrated_role(scope, family, name, _ASSET_DIGEST)
    compared = calibration.resolve_calibrated_comparisons(
        scope, ((family, comparison),), _ASSET_DIGEST
    )
    # Then: the existing analytic numerical owner remains responsible.
    assert direct is None
    assert not isinstance(compared, NoEvidence)
    assert dict(compared) == {comparison: None}


def test_should_preserve_bf16_disposition_when_the_same_master_name_is_listed_only_for_fp32(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: actual BF16-mode calibration, distinct from FP32-mode failed controls.
    scope = replace(_scope("2a", "bf16"), phase_id="apply01")
    name = "blocks.00000000.down_projection.weight"
    # When: the existing BF16 resolver runs with and without the new finite inventory join.
    observed = calibration.resolve_calibrated_role(scope, "masters", name, _ASSET_DIGEST)
    with monkeypatch.context() as baseline:
        baseline.setattr(calibration, "_wrong_answer_refusal", lambda *_arguments: None)
        original = calibration.resolve_calibrated_role(scope, "masters", name, _ASSET_DIGEST)
    # Then: even the original asset-identity refusal is retained, not a new FP32-only reason.
    assert observed == original
    assert isinstance(observed, NoEvidence)
    assert observed.reason_id == "calibrated_owning_asset_identity"


def test_should_preserve_whole_refusal_when_optimizer_reports_independent_roles() -> None:
    # Given: a tiny existing fixture for selector/composition, not case qualification.
    context = _context(q8=False)
    graph, optimizer, golden, asset, bindings = context
    original = _compare(context, golden)
    scope = replace(_scope("3", "fp32"), phase_id="apply03")
    # When: the real optimizer owner composes exact failed-control role refusals with other rows.
    observed = compare_optimizer_apply_roles(
        graph=graph,
        optimizer=optimizer,
        golden=golden,
        candidate=golden,
        asset=asset,
        route_bindings=bindings,
        envelope_catalog=canonical_elementary_envelope_catalog(),
        calibrated_scope=scope,
    )
    # Then: unscoped numerical behavior stays intact, and independent passes cannot admit the case.
    assert original.status == "pass"
    assert type(observed.whole_asset_result) is ComparisonNoEvidence
    assert observed.whole_asset_result.reason_id == "wrong_answer_control_not_rejected"
    selected = dict(observed.comparisons)["input_projection.weight.master_parameter"]
    assert type(selected) is NoEvidence
    assert selected.reason_id == observed.whole_asset_result.reason_id
    unlisted = dict(observed.comparisons)["output_projection.weight.master_parameter"]
    assert type(unlisted) is NumericComparisonDiagnostic
    assert unlisted.passed
    assert observed.exact_failure_reason_ids == ()


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("missing", id="missing-inventory"),
        pytest.param("empty", id="empty-inventory"),
        pytest.param("duplicate", id="duplicate-identity"),
        pytest.param("mode", id="bf16-mode"),
        pytest.param("family", id="non-master-family"),
        pytest.param("parts", id="truncated-identity"),
        pytest.param("name", id="comparison-id-not-stored-name"),
    ],
)
def test_should_refuse_malformed_not_checked_inventory_when_policy_is_read(
    fault: str, tmp_path: Path
) -> None:
    # Given: one independent defect in an otherwise current canonical-JSON policy specimen.
    policy = json.loads((_ROOT / "spec/decisions/TOL-001.json").read_bytes())
    scope = policy["normative_value"]["scope"]
    inventory = scope["not_checked_inventory"]
    if fault == "missing":
        del scope["not_checked_inventory"]
    elif fault == "empty":
        scope["not_checked_inventory"] = []
    elif fault == "duplicate":
        inventory.append(copy.deepcopy(inventory[0]))
    elif fault == "mode":
        inventory[0][2] = "bf16"
    elif fault == "family":
        inventory[0][4] = "moments"
    elif fault == "parts":
        inventory[0].pop()
    else:
        inventory[0][5] += ".master_parameter"
    path = tmp_path / "spec/decisions/TOL-001.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(rfc8785.dumps(policy))
    # When: the ordinary current policy reader validates the finite selection contract.
    # Then: absent or malformed exclusions cannot silently become analytic PASS paths.
    with pytest.raises(CanonicalReferenceError, match="not-checked"):
        evidence.comparison_policy(tmp_path)
