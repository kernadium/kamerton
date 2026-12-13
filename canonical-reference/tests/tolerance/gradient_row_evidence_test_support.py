"""Temporary verifier fixtures, not an installed calibration or new qualification evidence."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rfc8785

from kamerton_canonical.data_type import immutable_float64_tensor
from kamerton_canonical.diagnostics import gradient_row_evidence as evidence
from kamerton_canonical.diagnostics import tolerance_calibration as calibration
from kamerton_canonical.diagnostics.norm2 import scaled_rms_norm
from kamerton_canonical.diagnostics.tolerance_calibration_records import (
    CalibratedRoleIdentity,
    CalibratedRoleTolerance,
    CalibratedToleranceScope,
    calibrated_record_values,
)
from kamerton_canonical.diagnostics.tolerance_numeric import (
    NumericComparisonDiagnostic,
    numeric_comparison_diagnostic,
)
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.suite.suite_records import encode_case_manifest
from kamerton_canonical.tensorpack import TensorRecord, encode_tensorpack
from tests.diagnostics.calibration_test_support import (
    SyntheticRowSpec,
    synthetic_row,
    write_calibration_checkout,
)
from tests.tolerance.gradient_row_fixture_support import FrozenGradientRowFixture
from witnesses.pytorch_witnesses.pytorch_suite import load_current_witness_suite

_ROOT = Path(__file__).resolve().parents[3]
# The whole-matrix limit the original study's calibration recorded for each frozen role;
# every value matches that recorded calibration.
ORIGINAL_STUDY_WHOLE_MATRIX_LIMITS: dict[tuple[str, str, str], float] = {
    ("1a", "phase01", "blocks.00000000.down_projection.weight"): 8.945983489950974e-06,
    ("1a", "phase01", "blocks.00000000.gate_projection.weight"): 1.0373566625207028e-05,
    ("1a", "phase01", "blocks.00000000.up_projection.weight"): 7.372373793810469e-06,
    ("1a", "phase01", "blocks.00000001.down_projection.weight"): 1.2818336425149494e-08,
    ("1a", "phase01", "blocks.00000001.gate_projection.weight"): 5.6249530396860916e-09,
    ("1a", "phase01", "blocks.00000001.up_projection.weight"): 5.5645971243477605e-09,
    ("2a", "apply02", "blocks.00000000.gate_projection.weight"): 1.61267786771671e-07,
    ("2a", "apply02", "blocks.00000000.up_projection.weight"): 2.277202375420487e-07,
    ("2a", "apply02", "input_projection.weight"): 5.006376147051717e-06,
    ("2a", "apply03", "blocks.00000000.down_projection.weight"): 9.208775191476632e-06,
    ("2a", "apply03", "blocks.00000000.gate_projection.weight"): 4.0851639426473375e-06,
    ("2a", "apply03", "blocks.00000000.up_projection.weight"): 3.386340500287527e-06,
    ("2a", "apply03", "blocks.00000001.down_projection.weight"): 6.50405889476732e-06,
    ("2a", "apply03", "blocks.00000001.gate_projection.weight"): 2.4003098546553e-06,
    ("2a", "apply03", "blocks.00000001.up_projection.weight"): 2.6664115220131062e-06,
    ("2a", "apply03", "input_projection.weight"): 1.1381507494616e-05,
    ("2a", "apply04", "blocks.00000000.down_projection.weight"): 2.5061363829495573e-05,
    ("2a", "apply04", "blocks.00000000.gate_projection.weight"): 7.480630981171187e-06,
    ("2a", "apply04", "blocks.00000000.up_projection.weight"): 7.025315893475041e-06,
    ("2a", "apply04", "blocks.00000001.down_projection.weight"): 1.7025919207820937e-05,
    ("2a", "apply04", "blocks.00000001.gate_projection.weight"): 6.346688732114299e-06,
    ("2a", "apply04", "blocks.00000001.up_projection.weight"): 6.302531541029667e-06,
    ("2a", "apply04", "input_projection.weight"): 1.8662076984069942e-05,
    ("2b", "apply04", "blocks.00000000.gate_projection.weight"): 1.666129831761909e-10,
    ("3", "apply03", "blocks.00000000.down_projection.weight"): 1.2039223589168122e-09,
    ("3", "apply04", "blocks.00000000.gate_projection.weight"): 1.697401178858042e-10,
}


def install_verifier_fixture(
    root: Path,
    fixture: FrozenGradientRowFixture,
    monkeypatch: pytest.MonkeyPatch,
    *,
    controls_met: bool = True,
) -> tuple[CalibratedToleranceScope, dict[str, Any]]:
    """Designate one temporary verifier input, without installing repository policy."""

    policy = root / "spec/decisions/TOL-001.json"
    policy.parent.mkdir(parents=True)
    policy.write_bytes((_ROOT / "spec/decisions/TOL-001.json").read_bytes())
    case = next(
        row
        for row in load_current_witness_suite(_ROOT).cases
        if (row.manifest.roster_id, row.manifest.numeric_mode) == (fixture.identity[0], "bf16")
    )
    # The synthetic root is repository-shaped: answer_directory refuses a store that does not exist.
    (root / "docs/evidence/goldens/tolerance-calibration").mkdir(parents=True)
    scope = CalibratedToleranceScope(
        source_root=root,
        calibration_data_directory=answer_directory(
            root, "docs/evidence/goldens/tolerance-calibration"
        ),
        case_id=case.manifest.case_id,
        roster_id=fixture.identity[0],
        case_manifest_sha256=case.manifest_sha256,
        phase_id=fixture.identity[1],
        numeric_mode="bf16",
        manifest_payload=encode_case_manifest(case.manifest),
    )
    document: dict[str, Any] = {
        "schema": evidence.GRADIENT_ROW_CALIBRATION_SCHEMA,
        "decision_id": evidence.comparison_policy(root)["decision_id"],
        "rows": [
            {
                "identity": [
                    *scope.case_identity,
                    scope.phase_id,
                    "graph",
                    fixture.identity[2],
                ],
                "scenario": fixture.identity[0],
                "control_screen_met": controls_met,
                "shape": list(fixture.center.shape),
                "canonical_payload_sha256": hashlib.sha256(fixture.canonical.payload).hexdigest(),
                "center_payload_sha256": hashlib.sha256(fixture.center.payload).hexdigest(),
                "profile_payload_sha256s": {
                    **{
                        label: hashlib.sha256(record.payload).hexdigest()
                        for label, record in zip(("A", "P", "F"), fixture.profiles, strict=True)
                    },
                    "T": hashlib.sha256(fixture.center.payload).hexdigest(),
                },
                "row_bounds": {
                    "element_count": fixture.center.shape[1],
                    "reference_rms": [bound.reference_rms for bound in fixture.allowances],
                    "maximum_profile_rms_error": [
                        bound.maximum_profile_rms_error for bound in fixture.allowances
                    ],
                    "storage_floor": [bound.storage_floor for bound in fixture.allowances],
                    "limit": [bound.limit for bound in fixture.allowances],
                },
            }
        ],
    }
    write_verifier_artifact(scope, document, monkeypatch)
    return scope, document


def write_verifier_artifact(
    scope: CalibratedToleranceScope,
    document: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicitly designate the synthetic validator input, not a claimed production calibration."""
    path = scope.source_root / evidence.GRADIENT_ROW_CALIBRATION_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = rfc8785.dumps(document)
    path.write_bytes(payload)
    monkeypatch.setattr(
        evidence, "GRADIENT_ROW_CALIBRATION_SHA256", hashlib.sha256(payload).hexdigest()
    )


def parent_diagnostic(
    fixture: FrozenGradientRowFixture, candidate: TensorRecord
) -> NumericComparisonDiagnostic:
    """Use the actual retained whole-matrix limit, not a manufactured permissive parent."""
    center, _ = calibrated_record_values(fixture.center)
    values, _ = calibrated_record_values(candidate)
    return numeric_comparison_diagnostic(
        comparison_id=fixture.identity[2],
        golden=center,
        candidate=values,
        absolute_limit=ORIGINAL_STUDY_WHOLE_MATRIX_LIMITS[fixture.identity],
        relative_accumulation_limit=None,
        _empirical_rms=True,
        _canonical_values=calibrated_record_values(fixture.canonical)[0],
    )


def install_row_and_whole_checkout(
    root: Path,
    fixture: FrozenGradientRowFixture,
    monkeypatch: pytest.MonkeyPatch,
    *,
    asset_sha: str,
    controls_met: bool = True,
) -> tuple[CalibratedToleranceScope, CalibratedRoleTolerance, dict[str, Any]]:
    """Install both whole-matrix and compact gradient-row calibration in a temporary checkout."""
    scope, row_doc = install_verifier_fixture(root, fixture, monkeypatch, controls_met=controls_met)
    center_values, _ = calibrated_record_values(fixture.center)
    profile_arrays = tuple(calibrated_record_values(item)[0] for item in fixture.profiles)
    max_rms = max(
        scaled_rms_norm(immutable_float64_tensor(arr - center_values), "profile")
        for arr in profile_arrays
    )
    max_store = max(float(np.max(np.abs(arr - center_values))) for arr in profile_arrays)
    assert (
        max(1.10 * max_rms, 1.3e-6 * scaled_rms_norm(center_values, "H1"))
        == ORIGINAL_STUDY_WHOLE_MATRIX_LIMITS[fixture.identity]
    )
    pack_bytes = encode_tensorpack((fixture.center,))
    pack_sha = hashlib.sha256(pack_bytes).hexdigest()
    pack_rel = f"objects/sha256/{pack_sha[:2]}/{pack_sha}"
    identity: CalibratedRoleIdentity = (
        *scope.case_identity,
        scope.phase_id,
        "graph",
        fixture.identity[2],
    )
    cal_doc: dict[str, Any] = json.loads((_ROOT / calibration.CALIBRATION_PATH).read_bytes())
    center_index = len(cal_doc["center_tensorpacks"])
    cal_doc["center_tensorpacks"].append(
        {
            "identity": list(identity[:5]),
            "tensorpack": {"path": pack_rel, "sha256": pack_sha, "byte_count": len(pack_bytes)},
            "record_count": 1,
        }
    )
    target_row = synthetic_row(
        SyntheticRowSpec(
            identity=identity,
            comparison_id=f"{fixture.identity[2]}_gradient",
            owning_asset_sha256=asset_sha,
            canonical=fixture.canonical,
            center=fixture.center,
            maximum_rms_error=max_rms,
            maximum_store_error=max_store,
            center_tensorpack_index=center_index,
        )
    )
    cal_doc["rows"] = [
        target_row if tuple(row["identity"]) == identity else row for row in cal_doc["rows"]
    ]
    policy = json.loads((_ROOT / "spec/decisions/TOL-001.json").read_bytes())
    data_dir = write_calibration_checkout(root, policy, cal_doc, {pack_rel: pack_bytes})
    updated_scope = replace(scope, calibration_data_directory=data_dir)
    role = calibration.resolve_calibrated_role(
        updated_scope, "graph", fixture.identity[2], asset_sha
    )
    assert isinstance(role, CalibratedRoleTolerance)
    return updated_scope, role, row_doc
