"""Proofs for fail-closed subnormal-flush handling across FP32, BF16, rows, and graphs."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from kamerton_canonical.data_type import immutable_float64_tensor
from kamerton_canonical.diagnostics import tolerance_calibration as calibration
from kamerton_canonical.diagnostics.elementary_envelope import canonical_elementary_envelope_catalog
from kamerton_canonical.diagnostics.tolerance import derive_bfloat16_discrete_gate
from kamerton_canonical.diagnostics.tolerance_asset_records import (
    ComparisonToleranceAsset,
    GraphPhaseToleranceAsset,
)
from kamerton_canonical.diagnostics.tolerance_calibration_records import (
    CalibratedComparisonDiagnostic,
    CalibratedRoleIdentity,
    CalibratedRoleTolerance,
    calibrated_record_values,
)
from kamerton_canonical.diagnostics.tolerance_comparison import compare_graph_phase_tensors
from kamerton_canonical.diagnostics.tolerance_elementwise import ElementwiseViolation
from kamerton_canonical.diagnostics.tolerance_numeric import (
    NumericComparisonDiagnostic,
    ToleranceComparisonVerdict,
    compare_gradient_rows,
    derive_gradient_row_allowances,
    gross_error_diagnostic,
    numeric_comparison_diagnostic,
)
from tests.diagnostics.calibration_test_support import (
    ROOT,
    SyntheticRowSpec,
    bf16_record,
    fp32_record,
    replace_calibration_row,
    synthetic_row,
    synthetic_scope,
    write_calibration_checkout,
)
from tests.tolerance.test_tolerance_comparison import _asset

_MIN_NORMAL_FP32 = math.ldexp(1.0, -126)
_POS_SUBNORMAL = math.ldexp(1.0, -130)
_NEG_SUBNORMAL = -math.ldexp(1.0, -131)
_PRODUCTION_LIMIT = 1.0e-5
_EXPECTED_FP32_FLOOR_AT_FOUR = 5.2e-6
_ASSET_SHA = "c" * 64
_BF16_MIN_NORMAL_WORD = 0x0080
_BF16_POS_SUBNORMAL_WORD = 0x0040
_BF16_NEG_SUBNORMAL_WORD = 0x8020
_BF16_ONE_WORD = 0x3F80
_BF16_TWO_WORD = 0x4000
_BF16_POS_ZERO_WORD = 0x0000
_BF16_NEG_ZERO_WORD = 0x8000
_BF16_EXPECTED_MISMATCH_TWO = 2
_BF16_THIRD_INDEX = 2


def _bf16_asset(element_count: int) -> tuple[GraphPhaseToleranceAsset, ComparisonToleranceAsset]:
    graph_asset = _asset(bf16=True)
    base = graph_asset.comparisons[0]
    gate = derive_bfloat16_discrete_gate(
        tensor_kappa2=base.local_reduction.tensor_kappa2,
        exact_zero_reduction=base.local_reduction.exact_zero_reduction,
        reduction_extent=base.local_reduction.reduction_extent,
        element_count=element_count,
    )
    quantums = np.full(
        (element_count,), float(base.store_floor.per_coordinate_absolute_quantums[0])
    )
    floors = np.full((element_count,), float(base.per_coordinate_concrete_absolute_floors[0]))
    comparison = replace(
        base,
        shape=(element_count,),
        store_floor=replace(
            base.store_floor, per_coordinate_absolute_quantums=immutable_float64_tensor(quantums)
        ),
        per_coordinate_concrete_absolute_floors=immutable_float64_tensor(floors),
        bfloat16_discrete_gate=gate,
        cancellation_exempt_flat_indices=(),
    )
    return replace(graph_asset, comparisons=(comparison,)), comparison


def test_should_fail_closed_on_undeclared_subnormal_flush_when_production_limits_are_wide() -> None:
    # Given: a multi-element tensor mixing normal values with subnormals under realistic ~1e-5
    # production limits where |0 - 2^-130| is 34 orders of magnitude below L_rms and L_inf.
    golden = immutable_float64_tensor(
        np.asarray(
            [1.0, _MIN_NORMAL_FP32, _POS_SUBNORMAL, _NEG_SUBNORMAL, 0.0],
            dtype=np.float64,
        )
    )
    flushed_subnormals = immutable_float64_tensor(
        np.asarray([1.0, _MIN_NORMAL_FP32, 0.0, -0.0, 0.0], dtype=np.float64)
    )
    # When: judged on a flushing route versus a non-flushing route under production limits.
    flushing_pass = numeric_comparison_diagnostic(
        comparison_id="subnormal_mixed",
        golden=golden,
        candidate=flushed_subnormals,
        absolute_limit=_PRODUCTION_LIMIT,
        relative_accumulation_limit=None,
        max_abs_limit=_PRODUCTION_LIMIT,
        flushes_subnormals=True,
    )
    non_flushing_fail = numeric_comparison_diagnostic(
        comparison_id="subnormal_mixed",
        golden=golden,
        candidate=flushed_subnormals,
        absolute_limit=_PRODUCTION_LIMIT,
        relative_accumulation_limit=None,
        max_abs_limit=_PRODUCTION_LIMIT,
        flushes_subnormals=False,
    )
    # Then: flushing route accepts exact zero at subnormals; undeclared route fails closed even
    # though normwise and per-element errors are far below the 1e-5 production limits.
    assert flushing_pass.passed
    assert flushing_pass.elementwise_violation is None
    assert not non_flushing_fail.passed
    assert non_flushing_fail.failure_reason_ids == ("undeclared_subnormal_flush",)
    assert non_flushing_fail.first_violating_flat_index == _BF16_THIRD_INDEX
    assert non_flushing_fail.elementwise_violation == ElementwiseViolation(
        flat_index=_BF16_THIRD_INDEX,
        element_index=(_BF16_THIRD_INDEX,),
        expected=_POS_SUBNORMAL,
        actual=0.0,
        absolute_error=_POS_SUBNORMAL,
        limit=0.0,
    )
    # Flushing route STILL rejects 0.0 on normal 1.0 and wrong nonzero values outside limit.
    for candidate_values, expected_index in (
        ([0.0, _MIN_NORMAL_FP32, _POS_SUBNORMAL, _NEG_SUBNORMAL, 0.0], 0),
        ([1.0, _MIN_NORMAL_FP32, 1.0e-3, _NEG_SUBNORMAL, 0.0], _BF16_THIRD_INDEX),
    ):
        rejected = numeric_comparison_diagnostic(
            comparison_id="subnormal_mixed",
            golden=golden,
            candidate=immutable_float64_tensor(np.asarray(candidate_values, dtype=np.float64)),
            absolute_limit=10.0,
            relative_accumulation_limit=None,
            max_abs_limit=_PRODUCTION_LIMIT,
            flushes_subnormals=True,
        )
        assert not rejected.passed, expected_index
        assert "elementwise_limit" in rejected.failure_reason_ids
        assert rejected.elementwise_violation is not None
        assert rejected.elementwise_violation.flat_index == expected_index


def test_should_reject_flushed_subnormal_in_calibrated_diagnostic_when_route_is_undeclared(
    tmp_path: Path,
) -> None:
    # Given: a realistic multi-element calibrated FP32 tensor mixing normal values (1.0, 2.0, 4.0)
    # with a subnormal (2^-130), giving production floor L_inf = 5.2e-6 >> 2^-130.
    identity: CalibratedRoleIdentity = (
        "case1_benign_graph_v1",
        "1b",
        "bf16",
        "phase01",
        "graph",
        "output_projection.weight",
    )
    array = np.asarray([[1.0, 2.0], [4.0, _POS_SUBNORMAL]], dtype="<f4")
    record = fp32_record("output_projection.weight", array)
    canonical_values, _ = calibrated_record_values(record)
    row = synthetic_row(
        SyntheticRowSpec(
            identity=identity,
            comparison_id="output_projection.weight_gradient",
            owning_asset_sha256=_ASSET_SHA,
            canonical=record,
            center=record,
            maximum_rms_error=1.0e-6,
            maximum_store_error=2.0e-6,
        )
    )
    policy = json.loads((ROOT / "spec/decisions/TOL-001.json").read_bytes())
    cal_doc = replace_calibration_row(identity, row)
    data_dir = write_calibration_checkout(tmp_path, policy, cal_doc, {})
    base_scope = synthetic_scope(tmp_path, data_dir, ("1b", "bf16", "phase01"))
    flushed_candidate = immutable_float64_tensor(
        np.asarray([[1.0, 2.0], [4.0, 0.0]], dtype=np.float64)
    )
    # When: evaluated through calibrated_tensor_diagnostic with flushes_subnormals=False vs True.
    strict_role = calibration.resolve_calibrated_role(
        replace(base_scope, flushes_subnormals=False),
        "graph",
        "output_projection.weight",
        _ASSET_SHA,
    )
    flushing_role = calibration.resolve_calibrated_role(
        replace(base_scope, flushes_subnormals=True),
        "graph",
        "output_projection.weight",
        _ASSET_SHA,
    )
    assert isinstance(strict_role, CalibratedRoleTolerance)
    assert isinstance(flushing_role, CalibratedRoleTolerance)
    strict_result = calibration.calibrated_tensor_diagnostic(
        strict_role, (canonical_values, None), flushed_candidate
    )
    flushed_result = calibration.calibrated_tensor_diagnostic(
        flushing_role, (canonical_values, None), flushed_candidate
    )
    # Then: undeclared route fails closed with undeclared_subnormal_flush despite production
    # L_inf = 5.2e-6; declared flushing route passes with zero error norm.
    assert isinstance(strict_result, CalibratedComparisonDiagnostic)
    assert strict_result.max_abs_limit == _EXPECTED_FP32_FLOOR_AT_FOUR
    assert not strict_result.passed
    assert strict_result.failure_reason_ids == ("undeclared_subnormal_flush",)
    assert strict_result.elementwise_violation == ElementwiseViolation(
        flat_index=3,
        element_index=(1, 1),
        expected=_POS_SUBNORMAL,
        actual=0.0,
        absolute_error=_POS_SUBNORMAL,
        limit=0.0,
    )
    assert isinstance(flushed_result, CalibratedComparisonDiagnostic)
    assert flushed_result.passed
    assert flushed_result.error_norm == 0.0
    assert flushed_result.error_l2_norm == 0.0


def _bf16_ftz_diagnostic(
    owner: ComparisonToleranceAsset,
    golden_words: tuple[int, ...],
    candidate_words: tuple[int, ...],
    *,
    flushes_subnormals: bool,
) -> NumericComparisonDiagnostic:
    golden_values, golden_codes = calibrated_record_values(bf16_record("tensor", golden_words))
    cand_values, cand_codes = calibrated_record_values(bf16_record("tensor", candidate_words))
    return numeric_comparison_diagnostic(
        comparison_id="tensor",
        golden=golden_values,
        candidate=cand_values,
        absolute_limit=1.0,
        relative_accumulation_limit=None,
        golden_bf16_codes=golden_codes,
        candidate_bf16_codes=cand_codes,
        comparison_asset=owner,
        max_abs_limit=0.00390625,
        flushes_subnormals=flushes_subnormals,
    )


def test_should_apply_subnormal_flush_rule_when_bf16_discrete_gates_evaluate() -> None:
    # Given: BF16 tensor with normal boundary 0x0080, positive/negative subnormals, and 1.0.
    _graph_asset, owner = _bf16_asset(4)
    golden_words = (
        _BF16_MIN_NORMAL_WORD,
        _BF16_POS_SUBNORMAL_WORD,
        _BF16_NEG_SUBNORMAL_WORD,
        _BF16_ONE_WORD,
    )
    flushed_words = (
        _BF16_MIN_NORMAL_WORD,
        _BF16_NEG_ZERO_WORD,
        _BF16_POS_ZERO_WORD,
        _BF16_ONE_WORD,
    )
    # When: flushed subnormals and illegal mutations are judged under both route declarations.
    flushing_result = _bf16_ftz_diagnostic(
        owner, golden_words, flushed_words, flushes_subnormals=True
    )
    non_flushing = _bf16_ftz_diagnostic(
        owner, golden_words, flushed_words, flushes_subnormals=False
    )
    normal_zero = _bf16_ftz_diagnostic(
        owner,
        golden_words,
        (_BF16_POS_ZERO_WORD, _BF16_POS_SUBNORMAL_WORD, _BF16_NEG_SUBNORMAL_WORD, _BF16_ONE_WORD),
        flushes_subnormals=True,
    )
    wrong_nonzero = _bf16_ftz_diagnostic(
        owner,
        golden_words,
        (_BF16_MIN_NORMAL_WORD, 0x0001, _BF16_NEG_SUBNORMAL_WORD, _BF16_ONE_WORD),
        flushes_subnormals=True,
    )
    # Then: flushing route accepts flushed subnormals and rejects normal-zero or wrong-nonzero;
    # undeclared route fails with undeclared_subnormal_flush and discrete gates.
    assert flushing_result.passed, flushing_result.failure_reason_ids
    assert flushing_result.bf16_mismatch_count == 0
    assert flushing_result.maximum_nonexempt_bf16_code_distance == 0
    assert flushing_result.error_norm == 0.0
    assert not non_flushing.passed
    assert non_flushing.bf16_mismatch_count == _BF16_EXPECTED_MISMATCH_TWO
    assert "undeclared_subnormal_flush" in non_flushing.failure_reason_ids
    assert "bf16_mismatch_count" in non_flushing.failure_reason_ids
    assert "bf16_non_exempt_code_distance" in non_flushing.failure_reason_ids
    assert not normal_zero.passed
    assert "bf16_non_exempt_code_distance" in normal_zero.failure_reason_ids
    assert normal_zero.first_violating_flat_index == 0
    assert not wrong_nonzero.passed
    assert "bf16_non_exempt_code_distance" in wrong_nonzero.failure_reason_ids
    assert wrong_nonzero.first_violating_flat_index == 1


def test_should_skip_flushed_bf16_subnormals_when_reporting_count_overflow_index() -> None:
    # Given: index 1 is a lawfully flushed subnormal while indices 2 & 3 exceed permitted_count=1.
    _graph_asset, owner = _bf16_asset(4)
    overflow_golden, overflow_g_codes = calibrated_record_values(
        bf16_record(
            "tensor",
            (_BF16_ONE_WORD, _BF16_POS_SUBNORMAL_WORD, _BF16_ONE_WORD, _BF16_TWO_WORD),
        )
    )
    overflow_cand, overflow_c_codes = calibrated_record_values(
        bf16_record(
            "tensor",
            (_BF16_ONE_WORD, _BF16_POS_ZERO_WORD, _BF16_ONE_WORD + 1, _BF16_TWO_WORD + 1),
        )
    )
    # When: judged on a route declaring subnormal flush-to-zero.
    overflow_result = numeric_comparison_diagnostic(
        comparison_id="tensor",
        golden=overflow_golden,
        candidate=overflow_cand,
        absolute_limit=1.0,
        relative_accumulation_limit=None,
        golden_bf16_codes=overflow_g_codes,
        candidate_bf16_codes=overflow_c_codes,
        comparison_asset=owner,
        flushes_subnormals=True,
    )
    # Then: first_violating_flat_index points to the first true un-flushed mismatch (index 2).
    assert not overflow_result.passed
    assert overflow_result.failure_reason_ids == ("bf16_mismatch_count",)
    assert overflow_result.bf16_mismatch_count == _BF16_EXPECTED_MISMATCH_TWO
    assert overflow_result.first_violating_flat_index == _BF16_THIRD_INDEX


def test_should_forward_flushes_subnormals_when_rows_gross_guard_and_graph_compare_run(
    tmp_path: Path,
) -> None:
    # Given: all-subnormal vector, 2x2 matrix with one subnormal row, and uncalibrated BF16 graph.
    subnormal_vec = immutable_float64_tensor(
        np.asarray([_POS_SUBNORMAL, _NEG_SUBNORMAL], dtype=np.float64)
    )
    zero_vec = immutable_float64_tensor(np.zeros((2,), dtype=np.float64))
    center_matrix = immutable_float64_tensor(
        np.asarray([[1.0, 2.0], [_POS_SUBNORMAL, _NEG_SUBNORMAL]], dtype=np.float64)
    )
    flushed_matrix = immutable_float64_tensor(
        np.asarray([[1.0, 2.0], [0.0, 0.0]], dtype=np.float64)
    )
    allowances = derive_gradient_row_allowances(
        center_matrix, (center_matrix, center_matrix, center_matrix, center_matrix)
    )
    graph_asset, _comp = _bf16_asset(2)
    policy = json.loads((ROOT / "spec/decisions/TOL-001.json").read_bytes())
    cal_doc = json.loads((ROOT / calibration.CALIBRATION_PATH).read_bytes())
    data_dir = write_calibration_checkout(tmp_path, policy, cal_doc, {})
    base_scope = synthetic_scope(tmp_path, data_dir, ("1b", "bf16", "phase01"))
    golden_map = {"tensor": np.asarray([_BF16_ONE_WORD, _BF16_POS_SUBNORMAL_WORD], dtype=np.uint16)}
    candidate_map = {"tensor": np.asarray([_BF16_ONE_WORD, _BF16_POS_ZERO_WORD], dtype=np.uint16)}
    # When: evaluated under flushes_subnormals=True versus False.
    flushing_gross = gross_error_diagnostic(
        "sub_gross", subnormal_vec, zero_vec, flushes_subnormals=True
    )
    strict_gross = gross_error_diagnostic(
        "sub_gross", subnormal_vec, zero_vec, flushes_subnormals=False
    )
    flushed_rows = compare_gradient_rows(
        center_matrix, flushed_matrix, allowances, flushes_subnormals=True
    )
    strict_rows = compare_gradient_rows(
        center_matrix, flushed_matrix, allowances, flushes_subnormals=False
    )
    flushing_verdict = compare_graph_phase_tensors(
        asset=graph_asset,
        golden_tensors=golden_map,
        candidate_tensors=candidate_map,
        route_bindings=(),
        envelope_catalog=canonical_elementary_envelope_catalog(),
        calibrated_scope=replace(base_scope, flushes_subnormals=True),
    )
    strict_verdict = compare_graph_phase_tensors(
        asset=graph_asset,
        golden_tensors=golden_map,
        candidate_tensors=candidate_map,
        route_bindings=(),
        envelope_catalog=canonical_elementary_envelope_catalog(),
        calibrated_scope=replace(base_scope, flushes_subnormals=False),
    )
    # Then: every entry point honors the declared route flag and fails closed otherwise.
    assert flushing_gross is None
    assert strict_gross is not None
    assert "gross_error_on_no_evidence" in strict_gross.failure_reason_ids
    assert all(row.passed for row in flushed_rows)
    assert flushed_rows[1].error_rms == 0.0
    assert strict_rows[0].passed and not strict_rows[1].passed
    assert isinstance(flushing_verdict, ToleranceComparisonVerdict)
    assert flushing_verdict.status == "pass"
    assert isinstance(strict_verdict, ToleranceComparisonVerdict)
    assert strict_verdict.status == "fail"
