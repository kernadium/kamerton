"""Boundary tests for the executable graph TOL-001 predicates."""

from typing import cast

import numpy as np
import pytest

import kamerton_canonical.diagnostics.tolerance_comparison as comparison_module
from kamerton_canonical.data_type import Float64Tensor, immutable_float64_tensor
from kamerton_canonical.diagnostics.elementary_envelope import (
    canonical_elementary_envelope_catalog,
)
from kamerton_canonical.diagnostics.norm2 import upper_bound_norm2, upper_bound_product
from kamerton_canonical.diagnostics.tolerance import (
    compose_absolute_limit,
    derive_bfloat16_discrete_gate,
    derive_reduction_tolerance,
)
from kamerton_canonical.diagnostics.tolerance_asset_records import (
    ComparisonToleranceAsset,
    GraphPhaseToleranceAsset,
    IntrinsicReductionFloor,
    StoreFloor,
)
from kamerton_canonical.diagnostics.tolerance_comparison import (
    ComparisonNoEvidence,
    ToleranceComparisonVerdict,
    compare_graph_phase_tensors,
    numeric_comparison_diagnostic,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.kernels.numeric_trace import ReductionTrace

_EXPECTED_MISMATCH_COUNT = 2
_EXPECTED_CODE_DISTANCE = 3


def _immutable(values: np.ndarray[tuple[int, ...], np.dtype[np.float64]]) -> Float64Tensor:
    return immutable_float64_tensor(values)


def _directed_add(left: Float64Tensor, right: Float64Tensor) -> Float64Tensor:
    result = left + right
    return _immutable(np.where((left == 0.0) & (right == 0.0), 0.0, np.nextafter(result, np.inf)))


def _intrinsic_floors(cancellation_exempt: bool) -> tuple[IntrinsicReductionFloor, ...]:
    if not cancellation_exempt:
        return ()
    intrinsic_tolerance = derive_reduction_tolerance(
        ReductionTrace(
            "intrinsic",
            "test_sum",
            _immutable(np.asarray([1_000.0], dtype=np.float64)),
            _immutable(np.asarray([1_000.0], dtype=np.float64)),
            1,
        )
    )
    amplification = 1_024.0
    propagated = upper_bound_product(
        intrinsic_tolerance.absolute_near_zero_guard,
        amplification,
        "test intrinsic propagation",
    )
    return (
        IntrinsicReductionFloor(
            reduction_site="intrinsic",
            reduction_tolerance=intrinsic_tolerance,
            amplification_factor=amplification,
            propagated_absolute_floor=propagated,
            physical_reason_id="intrinsic_reduction_propagation",
        ),
    )


def _asset(*, bf16: bool, cancellation_exempt: bool = False) -> GraphPhaseToleranceAsset:
    shape = (2,)
    signed = _immutable(np.ones(shape, dtype=np.float64))
    local = derive_reduction_tolerance(ReductionTrace("tensor", "test_sum", signed, signed, 1))
    quantum_value = 2.0**-7 if bf16 else 0.0
    quantums = _immutable(np.full(shape, quantum_value, dtype=np.float64))
    store = StoreFloor(
        store_site="tensor",
        numeric_mode="bf16" if bf16 else "fp32",
        per_coordinate_absolute_quantums=quantums,
        absolute_quantum_norm=upper_bound_norm2(quantums, "test store quantum"),
        physical_reason_id="declared_store_result_quantum",
    )
    intrinsics = _intrinsic_floors(cancellation_exempt)
    composed = compose_absolute_limit(
        local.absolute_near_zero_guard,
        absolute_floors=(
            (store.physical_reason_id, store.absolute_quantum_norm),
            *((row.physical_reason_id, row.propagated_absolute_floor) for row in intrinsics),
        ),
        dependencies=(),
    )
    coordinates = _directed_add(local.per_coordinate_absolute_limits, quantums)
    for intrinsic_row in intrinsics:
        coordinates = _directed_add(
            coordinates,
            _immutable(np.full(shape, intrinsic_row.propagated_absolute_floor, dtype=np.float64)),
        )
    concrete = max(composed.absolute_limit, upper_bound_norm2(coordinates, "test coordinates"))
    gate = (
        derive_bfloat16_discrete_gate(
            tensor_kappa2=local.tensor_kappa2,
            exact_zero_reduction=local.exact_zero_reduction,
            reduction_extent=local.reduction_extent,
            element_count=2,
        )
        if bf16
        else None
    )
    exemptions = (
        tuple(int(index) for index in np.flatnonzero((coordinates > 2.0 * quantums).reshape(-1)))
        if bf16
        else ()
    )
    comparison = ComparisonToleranceAsset(
        comparison_id="tensor",
        shape=shape,
        numeric_mode="bf16" if bf16 else "fp32",
        local_reduction=local,
        store_floor=store,
        intrinsic_reduction_floors=intrinsics,
        dependencies=(),
        relative_accumulation_limit=local.relative_accumulation_limit,
        concrete_absolute_floor=concrete,
        per_coordinate_concrete_absolute_floors=coordinates,
        bfloat16_discrete_gate=gate,
        cancellation_exempt_flat_indices=exemptions,
        physical_reason_ids=("reduction_accumulation", "declared_store_result_quantum"),
    )
    return GraphPhaseToleranceAsset(
        asset_version="tol001_graph_phase_asset_v1",
        tolerance_decision_id="TOL-001",
        phase="canonical_forward_v1",
        numeric_mode="bf16" if bf16 else "fp32",
        comparisons=(comparison,),
        generation_route_contributions=(),
        route_envelope_requirements=(),
    )


def _compare_bf16(
    asset: GraphPhaseToleranceAsset, candidate_codes: np.ndarray[tuple[int], np.dtype[np.uint16]]
) -> ToleranceComparisonVerdict:
    result = compare_graph_phase_tensors(
        asset=asset,
        golden_tensors={"tensor": np.asarray([0x3F80, 0x3F80], dtype=np.uint16)},
        candidate_tensors={"tensor": candidate_codes},
        route_bindings=(),
        envelope_catalog=canonical_elementary_envelope_catalog(),
    )
    assert type(result) is ToleranceComparisonVerdict
    return result


def test_should_distinguish_normwise_boundary_when_candidate_moves_one_binary64_step() -> None:
    # Given: a zero reference and candidates exactly at and just above one absolute unit
    golden = _immutable(np.asarray([0.0], dtype=np.float64))

    # When: both candidates cross the same normwise predicate
    at_limit = numeric_comparison_diagnostic(
        comparison_id="tensor",
        golden=golden,
        candidate=_immutable(np.asarray([1.0], dtype=np.float64)),
        absolute_limit=1.0,
        relative_accumulation_limit=None,
    )
    above = numeric_comparison_diagnostic(
        comparison_id="tensor",
        golden=golden,
        candidate=_immutable(np.asarray([np.nextafter(1.0, np.inf)], dtype=np.float64)),
        absolute_limit=1.0,
        relative_accumulation_limit=None,
    )

    # Then: the boundary passes while its next binary64 value fails for the normwise reason
    assert at_limit.passed
    assert not above.passed
    assert above.failure_reason_ids == ("normwise_limit",)


def test_should_return_no_evidence_when_required_graph_role_is_missing() -> None:
    # Given: one complete graph asset with no candidate tensor for its required role
    asset = _asset(bf16=False)

    # When: role closure is checked before numeric comparison
    result = compare_graph_phase_tensors(
        asset=asset,
        golden_tensors={"tensor": np.ones(2, dtype=np.float32)},
        candidate_tensors={},
        route_bindings=(),
        envelope_catalog=canonical_elementary_envelope_catalog(),
    )

    # Then: the typed refusal names the exact missing candidate role
    assert type(result) is ComparisonNoEvidence
    assert result.reason_id == "comparison_role_closure"
    assert result.detail_ids == ("candidate:missing:tensor",)


def test_should_apply_bf16_gates_when_count_and_code_distance_fail_independently() -> None:
    # Given: a bf16 asset with both mismatch-count and nonexempt-distance rails
    asset = _asset(bf16=True)

    # When: separate candidates exceed each rail
    count_failure = _compare_bf16(asset, np.asarray([0x3F81, 0x3F81], dtype=np.uint16))
    rail_failure = _compare_bf16(asset, np.asarray([0x3F83, 0x3F80], dtype=np.uint16))

    # Then: each independent diagnostic records its own failure evidence
    assert count_failure.status == "fail"
    assert count_failure.comparisons[0].failure_reason_ids == ("bf16_mismatch_count",)
    assert count_failure.comparisons[0].bf16_mismatch_count == _EXPECTED_MISMATCH_COUNT
    assert count_failure.comparisons[0].bf16_permitted_mismatch_count == 1
    assert rail_failure.status == "fail"
    assert "bf16_non_exempt_code_distance" in rail_failure.comparisons[0].failure_reason_ids
    assert (
        rail_failure.comparisons[0].maximum_nonexempt_bf16_code_distance == _EXPECTED_CODE_DISTANCE
    )


def test_should_exempt_only_bf16_rail_when_count_and_normwise_gates_remain() -> None:
    # Given: a bf16 comparison whose first coordinate is cancellation-exempt
    asset = _asset(bf16=True, cancellation_exempt=True)

    # When: one and then two codes differ on exempt coordinates
    one_mismatch = _compare_bf16(asset, np.asarray([0x3F83, 0x3F80], dtype=np.uint16))
    two_mismatches = _compare_bf16(asset, np.asarray([0x3F83, 0x3F83], dtype=np.uint16))

    # Then: the distance rail is exempt while mismatch count remains binding
    assert one_mismatch.status == "pass"
    assert one_mismatch.comparisons[0].maximum_nonexempt_bf16_code_distance == 0
    assert two_mismatches.status == "fail"
    assert two_mismatches.comparisons[0].failure_reason_ids == ("bf16_mismatch_count",)


def test_should_fail_without_losing_diagnostics_when_bf16_candidate_is_nonfinite() -> None:
    # Given: one bf16 asset and a candidate whose first code is infinity
    asset = _asset(bf16=True)
    candidate = np.asarray([0x7F80, 0x3F80], dtype=np.uint16)

    # When: the nonfinite candidate reaches the comparison predicate
    result = _compare_bf16(asset, candidate)
    row = result.comparisons[0]

    # Then: failure retains the first index, reason, and infinite error norm
    assert result.status == "fail"
    assert row.first_violating_flat_index == 0
    assert "nonfinite_candidate" in row.failure_reason_ids
    assert row.error_norm == np.inf


def test_should_return_contract_refusals_when_mapping_or_tensor_shape_is_invalid() -> None:
    # Given: nonmapping, nonstring-key, nontensor, and wrong-dtype comparison evidence
    asset = _asset(bf16=False)
    comparison_asset = asset.comparisons[0]
    valid = {"tensor": np.zeros((2,), dtype=np.float32)}

    # When: mapping and tensor contract boundaries inspect each isolated value
    not_mapping = comparison_module._mapping_closure([], ("tensor",), "golden")
    nonstring = comparison_module._mapping_closure({1: object()}, ("tensor",), "golden")
    not_tensor = comparison_module._tensor_contract_problem([], comparison_asset, "candidate")
    wrong_dtype = comparison_module._tensor_contract_problem(
        np.zeros((2,), dtype=np.float64), comparison_asset, "candidate"
    )
    verdict = compare_graph_phase_tensors(
        asset=asset,
        golden_tensors=valid,
        candidate_tensors=cast(
            dict[str, comparison_module.GraphComparisonTensor],
            {"tensor": np.zeros((2,), dtype=np.float64)},
        ),
        route_bindings=(),
        envelope_catalog=canonical_elementary_envelope_catalog(),
    )

    # Then: each malformed evidence shape has a precise refusal and no numeric verdict
    assert not_mapping[1] == ("golden:not_a_mapping",)
    assert nonstring[1] == ("golden:non_string_id",)
    assert not_tensor == "candidate:tensor:not_a_tensor"
    assert wrong_dtype == "candidate:tensor:dtype_or_shape"
    assert type(verdict) is ComparisonNoEvidence
    assert verdict.reason_id == "comparison_tensor_contract"


def test_should_refuse_authenticated_golden_when_graph_tensor_is_nonfinite() -> None:
    # Given: one valid fp32 asset and an authenticated golden tensor containing NaN
    asset = _asset(bf16=False)
    candidate = {"tensor": np.zeros((2,), dtype=np.float32)}
    golden = {"tensor": np.asarray([np.nan, 0.0], dtype=np.float32)}

    # When: the tensor is decoded after its exact dtype and shape pass
    # Then: authenticated nonfinite golden data is refused as a configuration failure
    with pytest.raises(CanonicalReferenceError, match="golden graph tensor must be finite"):
        compare_graph_phase_tensors(
            asset=asset,
            golden_tensors=golden,
            candidate_tensors=candidate,
            route_bindings=(),
            envelope_catalog=canonical_elementary_envelope_catalog(),
        )


def test_should_decode_fp32_tensor_when_graph_mode_is_fp32() -> None:
    # Given: one exact fp32 graph tensor and its fp32 comparison asset
    raw = np.asarray([1.0, -2.0], dtype=np.float32)

    # When: the graph tensor decoder widens the values
    decoded, codes = comparison_module._decode_graph_tensor(raw, _asset(bf16=False).comparisons[0])

    # Then: values widen exactly and no bf16 code rail is attached
    np.testing.assert_array_equal(decoded, raw.astype(np.float64))
    assert codes is None
