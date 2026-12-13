"""Planted-bug proofs for gradient rows, per-element L_inf, median control, and 16x margin."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pytest

from kamerton_canonical.data_type import immutable_float64_tensor
from kamerton_canonical.diagnostics import gradient_row_evidence as row_evidence
from kamerton_canonical.diagnostics import tolerance_calibration as calibration
from kamerton_canonical.diagnostics.gradient_row_evidence import GradientRowComparisonDiagnostic
from kamerton_canonical.diagnostics.tolerance_calibration_records import (
    CalibratedComparisonDiagnostic,
    calibrated_record_values,
)
from kamerton_canonical.diagnostics.tolerance_elementwise import (
    ElementwiseViolation,
    apply_subnormal_flush,
    elementwise_allowance_limit,
)
from kamerton_canonical.diagnostics.tolerance_numeric import numeric_comparison_diagnostic
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.tolerance_evidence.tolerance_calibration_controls import (
    evaluate_stored_calibration_controls,
    five_percent_coverage,
    median_nonzero_flat_index,
)
from kamerton_canonical.runner.tolerance_evidence.tolerance_projection import (
    JoinedProjectionRole,
    project_numeric_role,
)
from tests.diagnostics.calibration_test_support import (
    assert_apf_pass,
    fp32_record,
    joined_fp32_role,
)
from tests.tolerance.gradient_row_evidence_test_support import install_row_and_whole_checkout
from tests.tolerance.gradient_row_fixture_support import frozen_row_fixtures
from tests.tolerance_calibration.test_tolerance_calibration import (
    current_canonical_records,
    current_role,
    current_rows,
    row_identity,
)

_EXPECTED_HALF_COVERAGE = 0.5
_EXPECTED_SEVEN_EIGHTHS_COVERAGE = 0.875
_ASSET_SHA = "b" * 64


@pytest.mark.parametrize(
    ("peak", "spread", "dtype", "expected_limit"),
    (
        pytest.param(1.0, 0.0, "bf16", 0.00390625, id="bf16-half-ulp-at-one"),
        pytest.param(1.5, 0.0, "bf16", 0.00390625, id="bf16-half-ulp-at-one-point-five"),
        pytest.param(8.0, 0.0, "bf16", 0.03125, id="bf16-half-ulp-at-eight"),
        pytest.param(math.ldexp(1.0, -126), 0.0, "bf16", math.ldexp(1.0, -134), id="bf16-min-norm"),
        pytest.param(math.ldexp(1.0, -133), 0.0, "bf16", math.ldexp(1.0, -134), id="bf16-subnorm"),
        pytest.param(0.0, 0.0, "bf16", 0.0, id="bf16-zero"),
        pytest.param(1.0, 0.01, "bf16", 0.011000000000000001, id="bf16-spread-dominates"),
        pytest.param(2.0, 0.0, "fp32", 2.6e-6, id="fp32-relative-floor"),
        pytest.param(2.0, 1.0e-3, "fp32", 0.0011, id="fp32-spread-dominates"),
    ),
)
def test_should_match_literal_elementwise_floors_when_limit_is_derived(
    peak: float,
    spread: float,
    dtype: Literal["fp32", "bf16"],
    expected_limit: float,
) -> None:
    # Given: a center tensor with an exact known maximum magnitude and witness store spread.
    center = immutable_float64_tensor(np.asarray([0.0, -peak], dtype=np.float64))
    # When: the per-element limit is computed from the stored dtype floor and 1.10 * E_inf.
    observed_limit = elementwise_allowance_limit(center, spread, dtype)
    # Then: the result equals the independent literal FP32 floor or 0.5-ULP BF16 floor.
    assert observed_limit == expected_limit


def test_should_reject_single_row_below_head_fault_when_row_calibration_is_installed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: frozen 1a/phase01 below-head gradient fixture whose planted fault evades whole-matrix
    # RMS and L_inf, wired end-to-end into calibrated_tensor_diagnostic.
    fixture = next(
        item
        for item in frozen_row_fixtures()
        if item.identity == ("1a", "phase01", "blocks.00000001.up_projection.weight")
    )
    _scope, role, _row_doc = install_row_and_whole_checkout(
        tmp_path, fixture, monkeypatch, asset_sha=_ASSET_SHA
    )
    center_values, _ = calibrated_record_values(fixture.center)
    canonical_values, _ = calibrated_record_values(fixture.canonical)
    candidate_values, _ = calibrated_record_values(fixture.candidate)
    profile_arrays = tuple(calibrated_record_values(item)[0] for item in fixture.profiles)
    # When: evaluated with row calibration uninstalled versus installed.
    installed_sha = row_evidence.GRADIENT_ROW_CALIBRATION_SHA256
    monkeypatch.setattr(row_evidence, "GRADIENT_ROW_CALIBRATION_SHA256", None)
    without_rows = calibration.calibrated_tensor_diagnostic(
        role, (canonical_values, None), candidate_values
    )
    monkeypatch.setattr(row_evidence, "GRADIENT_ROW_CALIBRATION_SHA256", installed_sha)
    with_rows = calibration.calibrated_tensor_diagnostic(
        role, (canonical_values, None), candidate_values
    )
    # Then: whole-matrix alone misses the single-row fault, row bounds reject it, and valid
    # C, H1, and A/P/F witness tensors still pass.
    assert isinstance(without_rows, CalibratedComparisonDiagnostic)
    assert without_rows.passed
    assert isinstance(with_rows, GradientRowComparisonDiagnostic)
    assert not with_rows.passed
    assert "below_head_gradient_row" in with_rows.failure_reason_ids
    assert with_rows.whole_tensor.passed
    assert any(not row.passed for row in with_rows.row_comparisons)
    for valid_tensor in (canonical_values, center_values, *profile_arrays):
        valid_result = calibration.calibrated_tensor_diagnostic(
            role, (canonical_values, None), valid_tensor
        )
        assert isinstance(valid_result, GradientRowComparisonDiagnostic)
        assert valid_result.passed


def test_should_reject_single_element_moment_fault_when_elementwise_bound_applies() -> None:
    # Given: live calibrated optimizer moment (2b/apply01) where 1-element 1.05x slips past RMS.
    moment_row = next(
        row
        for row in current_rows()
        if row_identity(row)
        == (
            "adamw32_four_apply_v1",
            "2b",
            "bf16",
            "apply01",
            "moments",
            "output_projection.weight.second_moment",
        )
    )
    moment_role = current_role(moment_row)
    moment_canonical, _ = calibrated_record_values(
        current_canonical_records()[moment_role.identity]
    )
    moment_center = (
        moment_canonical
        if moment_role.center is None
        else calibrated_record_values(moment_role.center)[0]
    )
    planted_flat = median_nonzero_flat_index(moment_canonical)
    assert planted_flat is not None
    mutated_moment = moment_canonical.copy()
    mutated_moment.flat[planted_flat] = float(
        np.float32(float(mutated_moment.flat[planted_flat]) * 1.05)
    )
    mutated_tensor = immutable_float64_tensor(mutated_moment)
    # When: judged by RMS alone versus calibrated_tensor_diagnostic with conjunctive L_inf.
    rms_only = numeric_comparison_diagnostic(
        comparison_id=moment_role.comparison_id,
        golden=moment_center,
        candidate=mutated_tensor,
        absolute_limit=moment_role.limit,
        relative_accumulation_limit=None,
        _empirical_rms=True,
        _canonical_values=moment_canonical,
    )
    calibrated_result = calibration.calibrated_tensor_diagnostic(
        moment_role, (moment_canonical, None), mutated_tensor
    )
    # Then: RMS alone slips; L_inf rejects with exact violating coordinate and independent bound.
    assert rms_only.passed
    assert isinstance(calibrated_result, CalibratedComparisonDiagnostic)
    assert not calibrated_result.passed
    assert calibrated_result.failure_reason_ids == ("elementwise_limit",)
    assert calibrated_result.first_violating_flat_index == planted_flat
    independent_limit = max(
        1.10 * moment_role.maximum_store_error,
        1.3e-6 * float(np.max(np.abs(moment_center))),
    )
    assert calibrated_result.max_abs_limit == independent_limit
    expected_coord = tuple(
        int(axis) for axis in np.unravel_index(planted_flat, moment_center.shape)
    )
    expected_val = float(moment_center.reshape(-1)[planted_flat])
    actual_val = float(mutated_tensor.reshape(-1)[planted_flat])
    assert calibrated_result.elementwise_violation == ElementwiseViolation(
        flat_index=planted_flat,
        element_index=expected_coord,
        expected=expected_val,
        actual=actual_val,
        absolute_error=abs(actual_val - expected_val),
        limit=independent_limit,
    )
    for sign in (-1.0, 0.0, 1.0):
        witness_like = moment_center.copy()
        witness_like.flat[0] = float(
            np.float32(float(witness_like.flat[0]) + sign * 0.5 * moment_role.maximum_store_error)
        )
        witness_result = calibration.calibrated_tensor_diagnostic(
            moment_role, (moment_canonical, None), immutable_float64_tensor(witness_like)
        )
        assert isinstance(witness_result, CalibratedComparisonDiagnostic)
        assert witness_result.passed


def test_should_reject_single_element_master_fault_when_rms_is_diluted() -> None:
    # Given: 64x64 master parameter with multi-step witness spread where 1-element 1.05x < L_rms.
    master_values = np.full((64, 64), 1.0, dtype=np.float32)
    name = "input_projection.weight"
    spread_a = master_values.copy()
    spread_a.flat[:2048] = np.float32(1.0 + 1.2e-3)
    spread_p = master_values.copy()
    spread_p.flat[:2048] = np.float32(1.0 - 1.2e-3)
    center = fp32_record(name, master_values)
    master_role = JoinedProjectionRole(
        identity=("adamw32_four_apply_v1", "2a", "bf16", "apply04", "masters", name),
        canonical=center,
        center=center,
        crosscheck=center,
        profiles=(
            ("A", fp32_record(name, spread_a)),
            ("P", fp32_record(name, spread_p)),
            ("F", center),
            ("T", center),
        ),
    )
    projected_master = project_numeric_role(master_role)
    # When: controls run against L_rms + conjunctive L_inf.
    controls = evaluate_stored_calibration_controls(
        projected_master, owner=None, count=None, pre_round=None
    )
    localized = next(
        item for item in controls.controls if item.label == "localized_median_factor1.05"
    )
    # Then: single-element 1.05x slips past RMS yet fails L_inf while A/P/F witnesses still pass.
    assert "normwise_limit" not in localized.diagnostic.failure_reason_ids
    assert localized.diagnostic.failure_reason_ids == ("elementwise_limit",)
    assert localized.diagnostic.elementwise_violation is not None
    assert localized.adequate_localized and localized.qualification == "rejected"
    assert controls.admitted_under_16x_margin
    assert_apf_pass(master_role, projected_master)


def test_should_select_median_nonzero_and_five_percent_coverage_when_tensor_has_zeros() -> None:
    # Given: a 2D tensor with exact zeros, a tiny tail element, and duplicate magnitudes.
    tensor = immutable_float64_tensor(
        np.asarray([[0.0, 2.0, -0.5, 4.0], [0.0, -2.0, 8.0, 1.0e-9]], dtype=np.float64)
    )
    zeros = immutable_float64_tensor(np.zeros((2, 2), dtype=np.float64))
    # When: median non-zero index and 5% coverage at literal L_inf = 0.05 are computed.
    selected_index = median_nonzero_flat_index(tensor)
    zero_index = median_nonzero_flat_index(zeros)
    coverage = five_percent_coverage(tensor, 0.05)
    # Then: lower median of sorted (|C_i|, i) selects flat index 1 and 4/8 elements exceed 0.05.
    assert selected_index == 1
    assert zero_index is None
    assert coverage == _EXPECTED_HALF_COVERAGE


def test_should_admit_only_under_16x_margin_when_median_fault_falls_between_margins() -> None:
    # Given: two roles with median |C| = 1.0 (S = 0.05), one with E_inf = 0.01 (1.1x < S < 16x)
    # and one with E_inf = 0.001 (S >= 16x).
    base = np.array([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.0]], dtype=np.float32)
    intermediate_role = joined_fp32_role(
        ("adamw32_four_apply_v1", "2a", "bf16", "apply04", "moments", "w.first_moment"),
        base,
        (0.01, -0.01, 0.0),
    )
    clean_role = joined_fp32_role(
        ("adamw32_four_apply_v1", "2a", "bf16", "apply01", "moments", "w.first_moment"),
        base,
        (0.001, -0.001, 0.0),
    )
    # When: stored calibration controls evaluate both roles.
    projected_mid = project_numeric_role(intermediate_role)
    mid_controls = evaluate_stored_calibration_controls(
        projected_mid, owner=None, count=None, pre_round=None
    )
    projected_clean = project_numeric_role(clean_role)
    clean_controls = evaluate_stored_calibration_controls(
        projected_clean, owner=None, count=None, pre_round=None
    )
    # Then: only the role satisfying S >= 16*E_inf is admitted, while the 1.1x indicator stays
    # separately reported and lawful A/P/F witnesses pass both roles.
    mid_localized = next(
        item for item in mid_controls.controls if item.label == "localized_median_factor1.05"
    )
    assert not mid_localized.diagnostic.passed
    assert "elementwise_limit" in mid_localized.diagnostic.failure_reason_ids
    assert mid_localized.exceeds_elementwise_margin is True
    assert mid_controls.admitted_under_1p1x_indicator is True
    assert mid_localized.adequate_localized is False
    assert mid_localized.qualification == "no_evidence/inadequate-localized"
    assert mid_controls.admitted_under_16x_margin is False
    assert mid_controls.coverage_5pct == _EXPECTED_SEVEN_EIGHTHS_COVERAGE
    assert_apf_pass(intermediate_role, projected_mid)
    clean_localized = next(
        item for item in clean_controls.controls if item.label == "localized_median_factor1.05"
    )
    assert clean_localized.adequate_localized is True
    assert clean_localized.qualification == "rejected"
    assert clean_controls.admitted_under_16x_margin is True
    assert clean_controls.admitted_under_1p1x_indicator is True
    assert_apf_pass(clean_role, projected_clean)


@pytest.mark.parametrize(
    ("case", "expected_fragment"),
    (
        pytest.param("non-bool-flush", "must be boolean", id="non-bool-flush"),
        pytest.param("negative-spread", "finite and nonnegative", id="negative-spread"),
        pytest.param("bad-dtype", "storage dtype is unsupported", id="unsupported-dtype"),
        pytest.param("bool-limit", "per-element limit", id="bool-limit"),
        pytest.param("negative-limit", "per-element limit", id="negative-limit"),
    ),
)
def test_should_refuse_invalid_elementwise_and_flush_arguments_when_contract_is_violated(
    case: str, expected_fragment: str
) -> None:
    # Given: a valid finite float64 tensor paired with one invalid flush, spread, dtype, or limit.
    tensor = immutable_float64_tensor(np.asarray([1.0, 2.0], dtype=np.float64))
    # When: the elementwise or subnormal-flush helper validates that malformed input.
    with pytest.raises(CanonicalReferenceError, match=expected_fragment) as caught:
        if case == "non-bool-flush":
            apply_subnormal_flush(tensor, tensor, flushes_subnormals=cast(Any, 1))
        elif case == "negative-spread":
            elementwise_allowance_limit(tensor, -0.1, "fp32")
        elif case == "bad-dtype":
            elementwise_allowance_limit(tensor, 0.0, cast(Any, "fp16"))
        elif case == "bool-limit":
            numeric_comparison_diagnostic(
                comparison_id="x",
                golden=tensor,
                candidate=tensor,
                absolute_limit=1.0,
                relative_accumulation_limit=None,
                max_abs_limit=cast(Any, True),
            )
        else:
            numeric_comparison_diagnostic(
                comparison_id="x",
                golden=tensor,
                candidate=tensor,
                absolute_limit=1.0,
                relative_accumulation_limit=None,
                max_abs_limit=-1.0,
            )
    # Then: every invalid argument fails closed with its named contract message.
    assert expected_fragment in str(caught.value)
