"""Planted-bug proofs for exact-dyadic BF16 count controls and calibrated FP32 masters."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import rfc8785

from kamerton_canonical.data_type import immutable_float64_tensor
from kamerton_canonical.diagnostics import tolerance_calibration as calibration
from kamerton_canonical.diagnostics.gradient_row_evidence import comparison_policy
from kamerton_canonical.diagnostics.tolerance import derive_bfloat16_discrete_gate
from kamerton_canonical.diagnostics.tolerance_asset_records import ComparisonToleranceAsset
from kamerton_canonical.diagnostics.tolerance_calibration_records import (
    CalibratedComparisonDiagnostic,
    CalibratedRoleIdentity,
    CalibratedRoleTolerance,
    calibrated_record_values,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.tolerance_evidence.tolerance_calibration_controls import (
    evaluate_stored_calibration_controls,
)
from kamerton_canonical.runner.tolerance_evidence.tolerance_projection import (
    JoinedProjectionRole,
    ProjectionIdentity,
    project_numeric_role,
)
from kamerton_canonical.runner.tolerance_evidence.tolerance_variants import proposed_bfloat16_count
from tests.diagnostics.calibration_test_support import (
    ROOT,
    SyntheticRowSpec,
    assert_apf_pass,
    bf16_record,
    fp32_record,
    fp64_record,
    replace_calibration_row,
    synthetic_row,
    synthetic_scope,
    write_calibration_checkout,
)
from tests.tolerance.test_tolerance_comparison import _asset

_ASSET_SHA = "b" * 64
_BF16_ONE_WORD = 0x3F80
_BF16_TWO_WORD = 0x4000
_BF16_FOUR_WORD = 0x4080
_BF16_EIGHT_WORD = 0x4100
_PLANTED_MASTER_INDEX = 3
_EXPECTED_BF16_HALF_ULP_AT_EIGHT = 0.03125
_EXPECTED_FP32_FLOOR_AT_TWO = 2.6e-6


def _bf16_owner(exempt_indices: tuple[int, ...]) -> ComparisonToleranceAsset:
    base = _asset(bf16=True).comparisons[0]
    gate = derive_bfloat16_discrete_gate(
        tensor_kappa2=base.local_reduction.tensor_kappa2,
        exact_zero_reduction=base.local_reduction.exact_zero_reduction,
        reduction_extent=base.local_reduction.reduction_extent,
        element_count=16,
    )
    quantums = np.full((16,), float(base.store_floor.per_coordinate_absolute_quantums[0]))
    floors = np.full((16,), float(base.per_coordinate_concrete_absolute_floors[0]))
    for exempt_index in exempt_indices:
        floors[exempt_index] = 4.0 * quantums[exempt_index]
    return replace(
        base,
        comparison_id="activation",
        shape=(16,),
        store_floor=replace(
            base.store_floor, per_coordinate_absolute_quantums=immutable_float64_tensor(quantums)
        ),
        per_coordinate_concrete_absolute_floors=immutable_float64_tensor(floors),
        bfloat16_discrete_gate=gate,
        cancellation_exempt_flat_indices=exempt_indices,
    )


def test_should_substitute_1ulp_count_plus_one_when_bf16_tensor_is_exact_dyadic() -> None:
    # Given: one exact dyadic BF16 tensor (RTZ == RNE) and one non-exact tensor with 1 RTZ flip.
    exact_words = (_BF16_ONE_WORD, _BF16_TWO_WORD, _BF16_FOUR_WORD, _BF16_EIGHT_WORD) * 4
    exact_bf16 = bf16_record("activation", exact_words)
    exact_pre_round = fp64_record("activation", (1.0, 2.0, 4.0, 8.0) * 4)
    identity: ProjectionIdentity = (
        "case1_adversarial_single_apply_v1",
        "1-adv",
        "bf16",
        "apply01",
        "graph",
        "activation",
    )
    exact_role = JoinedProjectionRole(
        identity=identity,
        canonical=exact_bf16,
        center=exact_bf16,
        crosscheck=exact_bf16,
        profiles=(("A", exact_bf16), ("P", exact_bf16), ("F", exact_bf16), ("T", exact_bf16)),
    )
    projected_exact = project_numeric_role(exact_role)
    owner_exact = _bf16_owner(exempt_indices=(0,))
    _, exact_codes = calibrated_record_values(exact_bf16)
    assert exact_codes is not None
    count_exact = proposed_bfloat16_count(
        owner_exact,
        exact_codes,
        {"A": exact_codes, "P": exact_codes, "F": exact_codes, "T": exact_codes},
    )
    wide_pre_round = fp64_record(
        "activation",
        (1.0 + 2.0**-8 + 2.0**-10, 2.0, 4.0, 8.0, *(1.0, 2.0, 4.0, 8.0) * 3),
    )
    wide_bf16 = bf16_record("activation", (0x3F81, *exact_words[1:]))
    wide_role = JoinedProjectionRole(
        identity=identity,
        canonical=wide_bf16,
        center=wide_bf16,
        crosscheck=wide_bf16,
        profiles=(("A", wide_bf16), ("P", wide_bf16), ("F", wide_bf16), ("T", wide_bf16)),
    )
    projected_wide = project_numeric_role(wide_role)
    owner_wide = _bf16_owner(exempt_indices=())
    _, wide_codes = calibrated_record_values(wide_bf16)
    assert wide_codes is not None
    count_wide = proposed_bfloat16_count(
        owner_wide,
        wide_codes,
        {"A": wide_codes, "P": wide_codes, "F": wide_codes, "T": wide_codes},
    )
    # When: stored calibration controls evaluate both BF16 tensors.
    exact_controls = evaluate_stored_calibration_controls(
        projected_exact, owner=owner_exact, count=count_exact, pre_round=exact_pre_round
    )
    wide_controls = evaluate_stored_calibration_controls(
        projected_wide, owner=owner_wide, count=count_wide, pre_round=wide_pre_round
    )
    # Then: only the exact-dyadic tensor substitutes 1-ULP count+1 flips while the wide tensor
    # remains no_evidence/count-not-strict; literal 0.5-ULP BF16 floor at max|H|=8.0 is 0.03125.
    assert exact_controls.elementwise_limit == _EXPECTED_BF16_HALF_ULP_AT_EIGHT
    count_item = next(
        item for item in exact_controls.controls if item.label == "full_store_1ulp_count_plus_one"
    )
    assert count_item.strict_count_discrimination is True
    assert count_item.qualification == "rejected"
    assert count_item.diagnostic.bf16_mismatch_count == count_exact.permitted_count + 1
    assert count_item.diagnostic.failure_reason_ids == ("bf16_mismatch_count",)
    assert exact_controls.admitted_under_16x_margin is True
    assert_apf_pass(
        exact_role, projected_exact, owner=owner_exact, permitted_count=count_exact.permitted_count
    )
    wide_count_item = next(
        item for item in wide_controls.controls if item.label == "full_direct_fp64_truncation"
    )
    assert wide_count_item.strict_count_discrimination is False
    assert wide_count_item.qualification == "no_evidence/count-not-strict"
    assert wide_controls.admitted_under_16x_margin is False


def test_should_count_exempt_words_when_all_coordinates_are_cancellation_exempt() -> None:
    # Given: an exact-dyadic BF16 tensor where every coordinate is cancellation-exempt
    # from the 2-ULP rail, yet TOL-001 still counts every differing stored word.
    exact_words = (_BF16_ONE_WORD, _BF16_TWO_WORD, _BF16_FOUR_WORD, _BF16_EIGHT_WORD) * 4
    exact_bf16 = bf16_record("activation", exact_words)
    exact_pre_round = fp64_record("activation", (1.0, 2.0, 4.0, 8.0) * 4)
    identity: ProjectionIdentity = (
        "case1_adversarial_single_apply_v1",
        "1-adv",
        "bf16",
        "apply01",
        "graph",
        "activation",
    )
    role = JoinedProjectionRole(
        identity=identity,
        canonical=exact_bf16,
        center=exact_bf16,
        crosscheck=exact_bf16,
        profiles=(("A", exact_bf16), ("P", exact_bf16), ("F", exact_bf16), ("T", exact_bf16)),
    )
    projected = project_numeric_role(role)
    owner = _bf16_owner(exempt_indices=tuple(range(16)))
    _, codes = calibrated_record_values(exact_bf16)
    assert codes is not None
    count = proposed_bfloat16_count(owner, codes, {"A": codes, "P": codes, "F": codes, "T": codes})
    # When: stored calibration controls build and evaluate the count control specimen.
    controls = evaluate_stored_calibration_controls(
        projected, owner=owner, count=count, pre_round=exact_pre_round
    )
    # Then: 1-ULP flips on exempt coordinates are counted by bf16_mismatch_count and fail
    # solely on bf16_mismatch_count (never the non-exempt distance rail), proving strictness.
    count_item = next(
        item for item in controls.controls if item.label == "full_store_1ulp_count_plus_one"
    )
    assert count_item.strict_count_discrimination is True
    assert count_item.qualification == "rejected"
    assert count_item.diagnostic.bf16_mismatch_count == count.permitted_count + 1
    assert count_item.diagnostic.maximum_nonexempt_bf16_code_distance == 0
    assert count_item.diagnostic.failure_reason_ids == ("bf16_mismatch_count",)
    assert controls.admitted_under_16x_margin is True
    assert_apf_pass(role, projected, owner=owner, permitted_count=count.permitted_count)


def _prepare_calibrated_fp32_master(
    tmp_path: Path,
) -> tuple[CalibratedRoleTolerance, np.ndarray[Any, np.dtype[np.float32]], dict[str, Any]]:
    fp32_identity: CalibratedRoleIdentity = (
        "adamw32_four_apply_v1",
        "2a",
        "fp32",
        "apply01",
        "masters",
        "blocks.00000000.down_projection.weight",
    )
    policy = copy.deepcopy(cast(dict[str, Any], comparison_policy(ROOT)))
    policy_scope = policy["normative_value"]["scope"]
    target_list = list(fp32_identity)
    assert target_list in policy_scope["not_checked_inventory"]
    policy_scope["not_checked_inventory"].remove(target_list)
    policy_scope["calibrated_inventory"].append(target_list)
    master_array = np.linspace(0.5, 2.0, 64, dtype=np.float32).reshape(8, 8)
    master_record = fp32_record("blocks.00000000.down_projection.weight", master_array)
    row = synthetic_row(
        SyntheticRowSpec(
            identity=fp32_identity,
            comparison_id="blocks.00000000.down_projection.weight.master_parameter",
            owning_asset_sha256=_ASSET_SHA,
            canonical=master_record,
            center=master_record,
            maximum_rms_error=1.0e-7,
            maximum_store_error=2.0e-7,
        )
    )
    cal_doc = replace_calibration_row(fp32_identity, row)
    data_dir = write_calibration_checkout(tmp_path, policy, cal_doc, {})
    scope = synthetic_scope(tmp_path, data_dir, ("2a", "fp32", "apply01"))
    resolved = calibration.resolve_calibrated_role(
        scope, "masters", "blocks.00000000.down_projection.weight", _ASSET_SHA
    )
    assert isinstance(resolved, CalibratedRoleTolerance)
    return resolved, master_array, policy


def test_should_admit_calibrated_fp32_master_when_registered_in_policy(
    tmp_path: Path,
) -> None:
    # Given: one FP32 not_checked_inventory master migrated into calibrated_inventory.
    resolved, master_array, policy = _prepare_calibrated_fp32_master(tmp_path)
    canonical_values = immutable_float64_tensor(master_array.astype(np.float64))
    variant_array = master_array.copy()
    variant_array.flat[0] = np.float32(float(variant_array.flat[0]) + 1.0e-7)
    doubled = immutable_float64_tensor((master_array * np.float32(2.0)).astype(np.float64))
    localized_array = master_array.copy()
    localized_array.flat[_PLANTED_MASTER_INDEX] = np.float32(
        float(localized_array.flat[_PLANTED_MASTER_INDEX]) * 1.05
    )
    # When: valid, doubled, and localized-fault candidates are evaluated through the same judge.
    pass_result = calibration.calibrated_tensor_diagnostic(
        resolved, (canonical_values, None), canonical_values
    )
    variant_result = calibration.calibrated_tensor_diagnostic(
        resolved,
        (canonical_values, None),
        immutable_float64_tensor(variant_array.astype(np.float64)),
    )
    doubled_result = calibration.calibrated_tensor_diagnostic(
        resolved, (canonical_values, None), doubled
    )
    localized_result = calibration.calibrated_tensor_diagnostic(
        resolved,
        (canonical_values, None),
        immutable_float64_tensor(localized_array.astype(np.float64)),
    )
    # Then: valid candidates pass with literal FP32 floor 2.6e-6, faults fail, and non-master
    # FP32 roles remain refused by policy validation.
    assert isinstance(pass_result, CalibratedComparisonDiagnostic)
    assert pass_result.passed and pass_result.max_abs_limit == _EXPECTED_FP32_FLOOR_AT_TWO
    assert isinstance(variant_result, CalibratedComparisonDiagnostic)
    assert variant_result.passed
    assert isinstance(doubled_result, CalibratedComparisonDiagnostic)
    assert not doubled_result.passed
    assert "normwise_limit" in doubled_result.failure_reason_ids
    assert "elementwise_limit" in doubled_result.failure_reason_ids
    assert isinstance(localized_result, CalibratedComparisonDiagnostic)
    assert not localized_result.passed
    assert "elementwise_limit" in localized_result.failure_reason_ids
    assert localized_result.elementwise_violation is not None
    assert localized_result.elementwise_violation.flat_index == _PLANTED_MASTER_INDEX
    bad_policy = copy.deepcopy(policy)
    bad_policy["normative_value"]["scope"]["calibrated_inventory"].append(
        [
            "adamw32_four_apply_v1",
            "2a",
            "fp32",
            "apply01",
            "moments",
            "output_projection.weight.first_moment",
        ]
    )
    bad_root = tmp_path / "bad_fp32_moment"
    (bad_root / "spec/decisions").mkdir(parents=True)
    (bad_root / "spec/decisions/TOL-001.json").write_bytes(rfc8785.dumps(bad_policy))
    with pytest.raises(CanonicalReferenceError, match="malformed selected identity"):
        comparison_policy(bad_root)
