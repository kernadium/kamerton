"""Stored-control serialization, discrete-binding, and specimen-contract refusal tests."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import cast

import numpy as np
import pytest

from kamerton_canonical.data_type import immutable_float64_tensor
from kamerton_canonical.diagnostics.tolerance import derive_bfloat16_discrete_gate
from kamerton_canonical.diagnostics.tolerance_asset_records import ComparisonToleranceAsset
from kamerton_canonical.diagnostics.tolerance_calibration_records import calibrated_record_values
from kamerton_canonical.engine.inference import ForwardResult
from kamerton_canonical.engine.training import BackwardResult
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.tolerance_evidence.tolerance_calibration_controls import (
    calibration_control_outcome_data,
    calibration_control_specimens,
    evaluate_stored_calibration_controls,
)
from kamerton_canonical.runner.tolerance_evidence.tolerance_projection import (
    JoinedProjectionRole,
    ProjectionIdentity,
    project_numeric_role,
)
from kamerton_canonical.runner.tolerance_evidence.tolerance_variants import (
    ProposedComparisonBinding,
    ToleranceGraphEvaluation,
    compare_proposed_tensor,
    evaluate_reference_baseline,
    proposed_bfloat16_count,
    tolerance_graph_records,
)
from kamerton_canonical.tensorpack import TensorRecord
from tests.diagnostics.calibration_test_support import (
    bf16_record,
    fp32_record,
    fp64_record,
    joined_fp32_role,
)
from tests.tolerance.test_tolerance_comparison import _asset
from tests.tolerance_calibration.tolerance_collection_test_support import tiny_training_material

_BF16_ONE_WORD = 0x3F80
_BF16_TWO_WORD = 0x4000
_TWO_ELEMENT_IDENTITY: ProjectionIdentity = (
    "case1_adversarial_single_apply_v1",
    "1-adv",
    "bf16",
    "apply01",
    "graph",
    "activation",
)


def _bf16_two_element_owner() -> ComparisonToleranceAsset:
    base = _asset(bf16=True).comparisons[0]
    gate = derive_bfloat16_discrete_gate(
        tensor_kappa2=base.local_reduction.tensor_kappa2,
        exact_zero_reduction=base.local_reduction.exact_zero_reduction,
        reduction_extent=base.local_reduction.reduction_extent,
        element_count=2,
    )
    quantums = np.full((2,), float(base.store_floor.per_coordinate_absolute_quantums[0]))
    floors = np.full((2,), float(base.per_coordinate_concrete_absolute_floors[0]))
    return replace(
        base,
        comparison_id="activation",
        shape=(2,),
        store_floor=replace(
            base.store_floor, per_coordinate_absolute_quantums=immutable_float64_tensor(quantums)
        ),
        per_coordinate_concrete_absolute_floors=immutable_float64_tensor(floors),
        bfloat16_discrete_gate=gate,
        cancellation_exempt_flat_indices=(),
    )


def test_should_serialize_canonical_control_outcomes_when_fp32_controls_run() -> None:
    # Given: a projected FP32 role evaluated through stored calibration controls.
    base = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    role = joined_fp32_role(
        ("adamw32_four_apply_v1", "2a", "bf16", "apply01", "moments", "w.first_moment"),
        base,
        (0.001, -0.001, 0.0),
    )
    projected = project_numeric_role(role)
    controls = evaluate_stored_calibration_controls(
        projected, owner=None, count=None, pre_round=None
    )
    # When: outcome records are serialized to canonical RFC-8785 JSON bytes.
    serialized = calibration_control_outcome_data(projected, controls)
    # Then: every control outcome is serialized with exact labels and numeric indicators.
    assert len(serialized) == len(controls.controls)
    decoded = [json.loads(item) for item in serialized]
    assert [row["label"] for row in decoded] == [item.label for item in controls.controls]
    assert projected.allowance is not None
    assert all(row["E_inf"] == projected.allowance.maximum_store_error for row in decoded)
    assert all(row["count_passed"] is True for row in decoded)


def test_should_fallback_to_truncation_when_bf16_tensor_is_smaller_than_count_plus_one() -> None:
    # Given: a 2-element exact-dyadic BF16 tensor with permitted_count equal to element count (2).
    exact_bf16 = bf16_record("activation", (_BF16_ONE_WORD, _BF16_TWO_WORD))
    pre_round = fp64_record("activation", (1.0, 2.0))
    role = JoinedProjectionRole(
        identity=_TWO_ELEMENT_IDENTITY,
        canonical=exact_bf16,
        center=exact_bf16,
        crosscheck=exact_bf16,
        profiles=(("A", exact_bf16), ("P", exact_bf16), ("F", exact_bf16), ("T", exact_bf16)),
    )
    projected = project_numeric_role(role)
    owner = _bf16_two_element_owner()
    _, codes = calibrated_record_values(exact_bf16)
    assert codes is not None
    count = replace(
        proposed_bfloat16_count(owner, codes, {"A": codes, "P": codes, "F": codes, "T": codes}),
        permitted_count=2,
    )
    # When: calibration_control_specimens builds the BF16 count specimen.
    specimens = dict(calibration_control_specimens(projected, pre_round, owner=owner, count=count))
    # Then: insufficient elements for count+1 flips retains full_direct_fp64_truncation.
    assert "full_direct_fp64_truncation" in specimens
    assert "full_store_1ulp_count_plus_one" not in specimens


def test_should_omit_localized_specimen_when_canonical_tensor_is_all_zero_with_variant_spread() -> (
    None
):
    # Given: an FP32 role whose canonical store is all zero while H1 and A are nonzero.
    zeros = fp32_record("w.first_moment", np.zeros((2, 2), dtype=np.float32))
    tiny_center = fp32_record("w.first_moment", np.full((2, 2), 1.0e-5, dtype=np.float32))
    spread = fp32_record("w.first_moment", np.full((2, 2), 0.25, dtype=np.float32))
    role = JoinedProjectionRole(
        identity=("adamw32_four_apply_v1", "2a", "bf16", "apply01", "moments", "w.first_moment"),
        canonical=zeros,
        center=tiny_center,
        crosscheck=tiny_center,
        profiles=(("A", spread), ("P", tiny_center), ("F", tiny_center), ("T", tiny_center)),
    )
    projected = replace(project_numeric_role(role), exact_kind=None)
    # When: calibration_control_specimens builds specimens for that all-zero non-exact role.
    labels = tuple(label for label, _ in calibration_control_specimens(projected, None))
    # Then: localized_median_factor1.05 is omitted because no nonzero coordinate exists.
    assert projected.allowance is not None and projected.allowance.maximum_store_error > 0
    assert labels == ("double", "zero", "sign_flip")


def test_should_refuse_signed_zero_cohort_disagreement_when_exact_cohort_control_runs() -> None:
    # Given: an exact cohort role whose center holds +0.0 and fixed specimen holds -0.0.
    pos_zero = fp32_record("cohort.state", np.array([0.0], dtype=np.float32))
    neg_zero = fp32_record("cohort.state", np.array([-0.0], dtype=np.float32))
    role = JoinedProjectionRole(
        identity=("adamw32_four_apply_v1", "2a", "bf16", "apply01", "cohort", "cohort.state"),
        canonical=pos_zero,
        center=pos_zero,
        crosscheck=pos_zero,
        profiles=(("A", pos_zero), ("P", pos_zero), ("F", pos_zero), ("T", pos_zero)),
    )
    projected = project_numeric_role(role)
    assert projected.allowance is None
    # When: stored controls compare the -0.0 specimen against the +0.0 exact cohort center.
    # Then: raw-bit vs numeric disagreement fails closed immediately.
    with pytest.raises(
        CanonicalReferenceError, match="exact cohort raw bits and numeric control disagree"
    ):
        evaluate_stored_calibration_controls(
            projected,
            owner=None,
            count=None,
            pre_round=None,
            fixed_specimens=(("signed_zero", neg_zero),),
        )


@pytest.mark.parametrize(
    ("fault", "expected_fragment"),
    [
        pytest.param("missing-discrete", "actual owning discrete data", id="bf16-missing-owner"),
        pytest.param("empty-fixed", "missing or duplicated fixed specimens", id="empty-fixed"),
        pytest.param("dup-fixed", "missing or duplicated fixed specimens", id="duplicate-fixed"),
        pytest.param("wrong-role", "fixed specimen stored role differs", id="wrong-specimen-role"),
        pytest.param(
            "missing-count", "lacks observed mismatch count", id="count-label-on-fp32-role"
        ),
    ],
)
def test_should_refuse_malformed_stored_control_inputs_when_contract_is_violated(
    fault: str, expected_fragment: str
) -> None:
    # Given: a valid projected role paired with one malformed control-contract input.
    if fault == "missing-discrete":
        bf16 = bf16_record("activation", (_BF16_ONE_WORD, _BF16_TWO_WORD))
        projected = project_numeric_role(
            JoinedProjectionRole(
                identity=_TWO_ELEMENT_IDENTITY,
                canonical=bf16,
                center=bf16,
                crosscheck=bf16,
                profiles=(("A", bf16), ("P", bf16), ("F", bf16), ("T", bf16)),
            )
        )
        with pytest.raises(CanonicalReferenceError, match=expected_fragment):
            evaluate_stored_calibration_controls(
                projected, owner=None, count=None, pre_round=fp64_record("activation", (1.0, 2.0))
            )
        return
    base = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    projected = project_numeric_role(
        joined_fp32_role(
            ("adamw32_four_apply_v1", "2a", "bf16", "apply01", "moments", "w.first_moment"),
            base,
            (0.001, -0.001, 0.0),
        )
    )
    canonical = dict(projected.records)["C"]
    specimens: tuple[tuple[str, TensorRecord], ...]
    if fault == "empty-fixed":
        specimens = ()
    elif fault == "dup-fixed":
        specimens = (("dup", canonical), ("dup", canonical))
    elif fault == "wrong-role":
        specimens = (("bad", replace(canonical, name="other.moment")),)
    else:
        specimens = (("full_direct_fp64_truncation", canonical),)
    # When: evaluate_stored_calibration_controls validates the malformed fixed specimens.
    # Then: every contract breach raises its named CanonicalReferenceError.
    with pytest.raises(CanonicalReferenceError, match=expected_fragment):
        evaluate_stored_calibration_controls(
            projected, owner=None, count=None, pre_round=None, fixed_specimens=specimens
        )


def test_should_refuse_tolerance_variants_when_discrete_binding_or_workload_is_invalid() -> None:
    # Given: a 2-element BF16 projected role and a tiny configuration record.
    exact_bf16 = bf16_record("activation", (_BF16_ONE_WORD, _BF16_TWO_WORD))
    projected = project_numeric_role(
        JoinedProjectionRole(
            identity=_TWO_ELEMENT_IDENTITY,
            canonical=exact_bf16,
            center=exact_bf16,
            crosscheck=exact_bf16,
            profiles=(("A", exact_bf16), ("P", exact_bf16), ("F", exact_bf16), ("T", exact_bf16)),
        )
    )
    assert projected.allowance is not None
    owner = _bf16_two_element_owner()
    values, codes = calibrated_record_values(exact_bf16)
    assert codes is not None
    bad_shape_codes = np.asarray([_BF16_ONE_WORD], dtype=np.uint16)
    mismatched_codes = np.asarray([_BF16_TWO_WORD, _BF16_ONE_WORD], dtype=np.uint16)
    material = tiny_training_material()
    no_workload = replace(material.configuration_record, workload_configuration=None)
    dummy_graph = ToleranceGraphEvaluation(
        "A", cast(ForwardResult, None), cast(BackwardResult, None)
    )
    # When: variant comparison and baseline helpers receive invalid discrete codes or workloads.
    # Then: every invalid discrete binding or missing workload fails closed.
    with pytest.raises(CanonicalReferenceError, match="stored words violate its owning role"):
        compare_proposed_tensor(
            values,
            values,
            values,
            projected.allowance,
            ProposedComparisonBinding("activation", owner, codes, bad_shape_codes, 0),
        )
    with pytest.raises(CanonicalReferenceError, match="do not decode from its stored words"):
        compare_proposed_tensor(
            values,
            values,
            values,
            projected.allowance,
            ProposedComparisonBinding("activation", owner, codes, mismatched_codes, 0),
        )
    with pytest.raises(CanonicalReferenceError, match="requires a saved loss workload"):
        tolerance_graph_records(no_workload, dummy_graph)
    with pytest.raises(CanonicalReferenceError, match="explicit BF16 or FP32 loss workload"):
        evaluate_reference_baseline(
            no_workload,
            material.parameter_registry,
            material.input_tensor,
            material.target,
            "batch-1",
        )
