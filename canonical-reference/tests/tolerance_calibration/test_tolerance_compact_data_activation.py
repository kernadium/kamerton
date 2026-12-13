"""Current finite selection and authenticated compact-data activation preflight."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from kamerton_canonical.diagnostics import gradient_row_evidence as rows
from kamerton_canonical.diagnostics import tolerance_calibration as calibration
from kamerton_canonical.diagnostics.tolerance_comparison_identity import calibrated_comparison_id
from kamerton_canonical.diagnostics.tolerance_resolution import NoEvidence
from kamerton_canonical.errors import CanonicalReferenceError
from tests.tolerance.tolerance_test_support import assert_unlisted_tuple_is_analytic
from tests.tolerance_calibration.test_tolerance_calibration import (
    current_rows,
    current_scope,
    row_identity,
)
from tests.tolerance_calibration.test_tolerance_scope_authentication import _scope
from witnesses.pytorch_witnesses.pytorch_suite import load_current_witness_suite

_ROOT = Path(__file__).resolve().parents[3]
_ROSTERS = ("1a", "1b", "1-adv", "2a", "2b", "3")


@pytest.mark.parametrize(
    "roster", _ROSTERS, ids=("case-1a", "case-1b", "case-1-adv", "case-2a", "case-2b", "case-3")
)
@pytest.mark.parametrize(
    "data_kind",
    ("missing", "wrong-bytes", "unregistered", "wrongdecision"),
    ids=("missing-data", "changed-data-bytes", "unregistered-data", "wrong-decision"),
)
def test_should_refuse_selected_bf16_when_the_current_data_binding_is_unavailable(
    roster: str,
    data_kind: str,
    tmp_path: Path,
) -> None:
    # Given: exact active rule and analytic inputs, without the approved compact data bytes.
    policy_path = tmp_path / "spec/decisions/TOL-001.json"
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    policy_path.write_bytes((_ROOT / "spec/decisions/TOL-001.json").read_bytes())
    target = tmp_path / calibration.CALIBRATION_PATH
    if data_kind != "missing":
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(
            b"not-json"
            if data_kind == "wrong-bytes"
            else json.dumps(
                {
                    "schema": "kamerton:tolerance_calibration:1.0",
                    "decision_sha256": data_kind,
                    "rows": [],
                }
            ).encode()
        )
    # The checkout is repository-shaped: answer_directory refuses a store that does not exist.
    (tmp_path / "docs/evidence/goldens/tolerance-calibration").mkdir(parents=True)
    row = next(row for row in current_rows() if row_identity(row)[1] == roster)
    identity = row_identity(row)
    scope = current_scope(identity, tmp_path)
    # When: direct and comparison resolvers reach this exact selected tuple.
    direct = calibration.resolve_calibrated_role(
        scope, identity[4], identity[5], str(row["owning_asset_sha256"])
    )
    compared = calibration.resolve_calibrated_comparisons(
        scope, ((identity[4], str(row["comparison_id"])),), str(row["owning_asset_sha256"])
    )
    # Then: neither absent data nor unauthenticated bytes can choose analytic fallback.
    for result in (direct, compared):
        assert isinstance(result, NoEvidence)
        assert result.reason_id == "calibrated_asset_evidence_unavailable"


@pytest.mark.parametrize(
    "roster", _ROSTERS, ids=("case-1a", "case-1b", "case-1-adv", "case-2a", "case-2b", "case-3")
)
@pytest.mark.parametrize("phase", ("current", "initial"), ids=("current-phase", "initial-phase"))
def test_should_keep_unlisted_tuples_analytic_when_selected_case_omits_exact_tuple(
    roster: str, phase: str
) -> None:
    # Given: a selected case but a stored name/phase absent from its finite calibration inventory.
    scope = _scope(roster)
    if phase == "initial":
        scope = replace(scope, phase_id="initial")
    name = "blocks.99999999.up_projection.weight"
    # When: the shared check queries both resolvers and the deferred row reader.
    # Then: selection never widens from an exact tuple to a whole case.
    assert_unlisted_tuple_is_analytic(scope, name)


@pytest.mark.parametrize(
    "roster", _ROSTERS, ids=("case-1a", "case-1b", "case-1-adv", "case-2a", "case-2b", "case-3")
)
def test_should_resolve_installed_row_calibration_and_refuse_when_pin_is_absent(
    roster: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: installed compact below-head gradient-row bounds across all six BF16 cases.
    scope = _scope(roster)
    # When: a selected below-head row is requested with the pin installed versus cleared.
    resolved = rows.resolve_gradient_row_evidence(scope, "blocks.00000000.up_projection.weight")
    monkeypatch.setattr(rows, "GRADIENT_ROW_CALIBRATION_SHA256", None)
    # Then: installed bounds authenticate and clearing the pin refuses without analytic fallback.
    assert isinstance(resolved, rows.GradientRowEvidence)
    assert len(resolved.bounds) == resolved.shape[0]
    with pytest.raises(CanonicalReferenceError, match="current-context row calibration"):
        rows.resolve_gradient_row_evidence(scope, "blocks.00000000.up_projection.weight")


@pytest.mark.parametrize(
    "stored_name",
    ("blocks.00000001.down_projection.weight", "blocks.00000001.gate_projection.weight"),
    ids=("live-1a-phase01-B1-down", "live-1a-phase01-B1-gate"),
)
def test_should_withhold_row_verdict_on_live_excluded_positions_when_pin_is_installed(
    stored_name: str,
) -> None:
    # Given: the live installed TOL-001 policy and compact row-calibration artifact.
    scope = _scope("1a")
    # When: row evidence is resolved for the two policy-excluded 1a/phase01 positions
    # alongside a row-checked sibling in the same block.
    excluded = rows.resolve_gradient_row_evidence(scope, stored_name)
    checked = rows.resolve_gradient_row_evidence(scope, "blocks.00000001.up_projection.weight")
    # Then: the excluded positions receive no row evidence while the checked sibling resolves.
    assert excluded is None
    assert isinstance(checked, rows.GradientRowEvidence)


def test_should_match_every_selected_spelling_when_current_assets_own_comparison_ids() -> None:
    # Given: all 838 selectors and actual authenticated current analytic assets, no calculations.
    policy = rows.comparison_policy(_ROOT)
    normative = policy["normative_value"]
    assert isinstance(normative, dict)
    inventory = normative["scope"]["calibrated_inventory"]
    suite = load_current_witness_suite(_ROOT)
    matched: set[tuple[str, ...]] = set()
    # When: each selected spelling is joined to its actual graph or optimizer owner.
    for case in suite.cases:
        for phase in case.phases:
            prefix = (
                case.manifest.case_id,
                case.manifest.roster_id,
                case.manifest.numeric_mode,
                phase.phase_id,
            )
            identities = [
                tuple(identity) for identity in inventory if tuple(identity[:4]) == prefix
            ]
            if not identities:
                continue
            graph_ids: set[str] = set()
            for role in (phase.forward_tolerance_role, phase.backward_tolerance_role):
                graph_ids.update(
                    item["comparison_id"]
                    for item in json.loads(suite.payload(case.reference(role)))["payload"][
                        "comparisons"
                    ]
                )
            optimizer_role = phase.phase_id + "_optimizer_tolerance"
            optimizer = (
                json.loads(suite.payload(case.reference(optimizer_role)))["payload"]
                if any(ref.role == optimizer_role for ref in case.manifest.artifacts)
                else None
            )
            for identity in identities:
                comparison = calibrated_comparison_id(identity[4], identity[5])
                if identity[4] == "graph":
                    assert comparison in graph_ids
                else:
                    assert optimizer is not None
                    if identity[4] == "masters":
                        owned = optimizer["master_parameters"]
                    elif identity[4] == "moments":
                        owned = [*optimizer["first_moments"], *optimizer["second_moments"]]
                    else:
                        owned = [optimizer["first_beta_product"], optimizer["second_beta_product"]]
                    assert comparison in {item["comparison_id"] for item in owned}
                matched.add(identity)
    # Then: the complete finite selector inventory has an authenticated owning comparison.
    assert matched == {tuple(identity) for identity in inventory}
