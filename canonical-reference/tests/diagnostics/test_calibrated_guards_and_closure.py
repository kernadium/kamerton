"""Unit and integration proofs for the no_evidence gross-error guard and calibration closure."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Literal

import numpy as np
import pytest

from kamerton_canonical.data_type import immutable_float64_tensor
from kamerton_canonical.diagnostics.elementary_envelope import canonical_elementary_envelope_catalog
from kamerton_canonical.diagnostics.native_graph_comparison import (
    NativeGraphComparisonArguments,
    compare_native_graph_roles,
)
from kamerton_canonical.diagnostics.tolerance_calibration_records import CalibratedRoleIdentity
from kamerton_canonical.diagnostics.tolerance_comparison import compare_graph_phase_tensors
from kamerton_canonical.diagnostics.tolerance_numeric import (
    ComparisonNoEvidence,
    NumericComparisonDiagnostic,
    ToleranceComparisonVerdict,
    gross_error_diagnostic,
)
from kamerton_canonical.diagnostics.tolerance_resolution import NoEvidence
from kamerton_canonical.engine import parameter_fingerprint
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    compare_optimizer_apply,
    compare_optimizer_apply_roles,
)
from kamerton_canonical.tensorpack import TensorRecord
from tests.diagnostics.calibration_test_support import (
    ROOT,
    assert_calibration_closure,
    expected_calibration_dispositions,
)
from tests.optimizer_tolerance.test_optimizer_tolerance_comparison import _context
from tests.tolerance.test_native_graph_comparison import _arguments
from tests.tolerance_calibration.test_tolerance_scope_authentication import _scope

_NO_EVIDENCE_GRAPH_NAME = "blocks.00000000.down_projection.weight"


def _mutate_fp32_record(record: TensorRecord, mutation: str) -> TensorRecord:
    values = np.frombuffer(record.payload, dtype="<f4").reshape(record.shape).copy()
    if mutation == "nan":
        values.flat[0] = np.float32(np.nan)
    elif mutation == "inf":
        values.flat[0] = np.float32(np.inf)
    elif mutation == "double":
        values = values * np.float32(2.0)
    elif mutation == "sign_flip":
        values = -values
    elif mutation == "zero":
        values = np.zeros_like(values)
    elif mutation == "half":
        values = values * np.float32(0.5)
    elif mutation == "small_1pct":
        values = values * np.float32(1.01)
    else:
        raise AssertionError(f"unexpected mutation {mutation}")
    return replace(record, payload=values.astype("<f4").tobytes())


def _with_observed(
    arguments: NativeGraphComparisonArguments,
    observed: tuple[TensorRecord, ...],
) -> NativeGraphComparisonArguments:
    return {
        "asset": arguments["asset"],
        "canonical_records": arguments["canonical_records"],
        "observed_records": observed,
        "comparison_ids": arguments["comparison_ids"],
        "scope": arguments["scope"],
        "route_bindings": arguments["route_bindings"],
        "envelope_catalog": arguments["envelope_catalog"],
    }


@pytest.mark.parametrize(
    "mutation",
    ("nan", "inf", "double", "sign_flip", "zero", "half"),
    ids=("nan", "inf", "double", "sign-flip", "exact-zero", "wrong-scale"),
)
def test_should_fail_gross_errors_when_graph_role_is_no_evidence(mutation: str) -> None:
    # Given: a real 1a/phase01 backward role whose calibration row is no_evidence.
    arguments = _arguments("bf16", "backward")
    mutated_records = tuple(
        _mutate_fp32_record(record, mutation) if record.name == _NO_EVIDENCE_GRAPH_NAME else record
        for record in arguments["canonical_records"]
    )
    asset = arguments["asset"]
    golden_map: dict[str, np.ndarray[Any, Any]] = {}
    candidate_map: dict[str, np.ndarray[Any, Any]] = {}
    record_by_id = {
        arguments["comparison_ids"][record.name]: record
        for record in arguments["canonical_records"]
    }
    mutated_by_id = {arguments["comparison_ids"][record.name]: record for record in mutated_records}
    for comparison in asset.comparisons:
        canonical_item = record_by_id.get(comparison.comparison_id)
        observed_item = mutated_by_id.get(comparison.comparison_id)
        if canonical_item is not None and observed_item is not None:
            dtype = "<u2" if comparison.numeric_mode == "bf16" else "<f4"
            golden_map[comparison.comparison_id] = np.frombuffer(
                canonical_item.payload, dtype=dtype
            ).reshape(comparison.shape)
            candidate_map[comparison.comparison_id] = np.frombuffer(
                observed_item.payload, dtype=dtype
            ).reshape(comparison.shape)
        else:
            zero_dtype = np.uint16 if comparison.numeric_mode == "bf16" else np.float32
            zero_tensor = np.zeros(comparison.shape, dtype=zero_dtype)
            golden_map[comparison.comparison_id] = zero_tensor
            candidate_map[comparison.comparison_id] = zero_tensor
    # When: judged through compare_native_graph_roles and compare_graph_phase_tensors.
    native_results = compare_native_graph_roles(**_with_observed(arguments, mutated_records))
    phase_result = compare_graph_phase_tensors(
        asset=asset,
        golden_tensors=golden_map,
        candidate_tensors=candidate_map,
        route_bindings=arguments["route_bindings"],
        envelope_catalog=arguments["envelope_catalog"],
        calibrated_scope=arguments["scope"],
    )
    # Then: gross corruption fails instead of being excused as NoEvidence.
    role_result = next(
        item.result for item in native_results if item.stored_name == _NO_EVIDENCE_GRAPH_NAME
    )
    assert isinstance(role_result, NumericComparisonDiagnostic)
    assert not role_result.passed
    assert "gross_error_on_no_evidence" in role_result.failure_reason_ids
    assert isinstance(phase_result, ToleranceComparisonVerdict)
    assert phase_result.status == "fail"
    assert any(
        "gross_error_on_no_evidence" in item.failure_reason_ids for item in phase_result.comparisons
    )


def test_should_preserve_no_evidence_when_graph_role_difference_is_small() -> None:
    # Given: unchanged and small 1% perturbations on a real no_evidence graph role.
    arguments = _arguments("bf16", "backward")
    small_records = tuple(
        _mutate_fp32_record(record, "small_1pct")
        if record.name == _NO_EVIDENCE_GRAPH_NAME
        else record
        for record in arguments["canonical_records"]
    )
    # When: both candidates are evaluated through compare_native_graph_roles.
    outcomes = [
        next(
            item.result
            for item in compare_native_graph_roles(**_with_observed(arguments, observed))
            if item.stored_name == _NO_EVIDENCE_GRAPH_NAME
        )
        for observed in (arguments["canonical_records"], small_records)
    ]
    # Then: small finite differences remain NoEvidence and never pass.
    for role_result in outcomes:
        assert isinstance(role_result, NoEvidence)
        assert role_result.reason_id == "calibrated_required_control_evidence"


def test_should_fail_gross_errors_and_keep_no_evidence_when_optimizer_role_is_not_checked() -> None:
    # Given: optimizer fixture with input_projection.weight in FP32 not_checked_inventory.
    graph, optimizer, golden, asset, bindings = _context(q8=True)
    scope = replace(_scope("3", "fp32"), phase_id="apply03")
    small_params = dict(golden.parameter_registry)
    small_params["input_projection.weight"] = small_params["input_projection.weight"] * np.float32(
        1.01
    )
    small_candidate = replace(
        golden,
        parameter_registry=small_params,
        optimizer_state=replace(
            golden.optimizer_state,
            parameter_generation_id=parameter_fingerprint(small_params),
        ),
    )
    exact_zero = immutable_float64_tensor(np.zeros((2, 2), dtype=np.float64))
    nonzero_mutation = immutable_float64_tensor(np.full((2, 2), 1.0e-4, dtype=np.float64))
    # When: gross mutations, a small 1% perturbation, and an exact-zero mutation are judged.
    gross_outcomes = []
    for factor in (2.0, -1.0, 0.0, 0.5):
        mutated_params = dict(golden.parameter_registry)
        mutated_params["input_projection.weight"] = mutated_params[
            "input_projection.weight"
        ] * np.float32(factor)
        candidate = replace(
            golden,
            parameter_registry=mutated_params,
            optimizer_state=replace(
                golden.optimizer_state,
                parameter_generation_id=parameter_fingerprint(mutated_params),
            ),
        )
        roles_result = compare_optimizer_apply_roles(
            graph=graph,
            optimizer=optimizer,
            golden=golden,
            candidate=candidate,
            asset=asset,
            route_bindings=bindings,
            envelope_catalog=canonical_elementary_envelope_catalog(),
            calibrated_scope=scope,
        )
        whole_result = compare_optimizer_apply(
            graph=graph,
            optimizer=optimizer,
            golden=golden,
            candidate=candidate,
            asset=asset,
            route_bindings=bindings,
            envelope_catalog=canonical_elementary_envelope_catalog(),
            calibrated_scope=scope,
        )
        gross_outcomes.append((roles_result, whole_result))
    small_result = compare_optimizer_apply_roles(
        graph=graph,
        optimizer=optimizer,
        golden=golden,
        candidate=small_candidate,
        asset=asset,
        route_bindings=bindings,
        envelope_catalog=canonical_elementary_envelope_catalog(),
        calibrated_scope=scope,
    )
    zero_unchanged = gross_error_diagnostic("zero_tensor", exact_zero, exact_zero)
    gross_zero = gross_error_diagnostic("zero_tensor", exact_zero, nonzero_mutation)
    # Then: gross errors and exact-zero mutations fail, while 1% finite error stays no_evidence.
    for roles_result, whole_result in gross_outcomes:
        assert isinstance(roles_result.whole_asset_result, ToleranceComparisonVerdict)
        assert roles_result.whole_asset_result.status == "fail"
        selected = dict(roles_result.comparisons)["input_projection.weight.master_parameter"]
        assert isinstance(selected, NumericComparisonDiagnostic)
        assert not selected.passed
        assert "gross_error_on_no_evidence" in selected.failure_reason_ids
        assert isinstance(whole_result, ToleranceComparisonVerdict)
        assert whole_result.status == "fail"
    assert isinstance(small_result.whole_asset_result, ComparisonNoEvidence)
    assert small_result.whole_asset_result.reason_id == "wrong_answer_control_not_rejected"
    assert zero_unchanged is None
    assert gross_zero is not None and not gross_zero.passed
    assert "gross_error_on_no_evidence" in gross_zero.failure_reason_ids


def test_should_close_live_roles_against_calibration_file_when_evaluated() -> None:
    # Given: real 1a/phase01 forward + backward outcomes judged by compare_native_graph_roles.
    def _is_1a_phase01_graph(identity: CalibratedRoleIdentity) -> bool:
        return (
            identity[1] == "1a"
            and identity[2] == "bf16"
            and identity[3] == "phase01"
            and identity[4] == "graph"
        )

    observed: dict[CalibratedRoleIdentity, Literal["checked", "no_evidence"]] = {}
    for phase in ("forward", "backward"):
        arguments = _arguments("bf16", phase)
        scope = arguments["scope"]
        for judgment in compare_native_graph_roles(**arguments):
            role_key = scope.role_identity("graph", judgment.stored_name)
            if isinstance(judgment.result, NumericComparisonDiagnostic):
                assert judgment.result.passed
                observed[role_key] = "checked"
            else:
                assert isinstance(judgment.result, NoEvidence)
                observed[role_key] = "no_evidence"
    # When: closure is asserted directly against spec/assets/tolerance/calibration.json.
    expected = expected_calibration_dispositions(ROOT, include=_is_1a_phase01_graph)
    closed = assert_calibration_closure(ROOT, observed, include=_is_1a_phase01_graph)
    # Then: observed keys and dispositions match calibration.json dynamically, and missing,
    # extra, or misclassified roles are rejected.
    assert closed == expected
    assert set(observed) == set(expected)
    first_checked = next(key for key, status in expected.items() if status == "checked")
    first_gap = next(key for key, status in expected.items() if status == "no_evidence")
    with pytest.raises(CanonicalReferenceError, match="missing=1"):
        assert_calibration_closure(
            ROOT,
            {key: value for key, value in observed.items() if key != first_checked},
            include=_is_1a_phase01_graph,
        )
    extra_key: CalibratedRoleIdentity = (*first_checked[:5], "extra.unexpected")
    with pytest.raises(CanonicalReferenceError, match="extra=1"):
        assert_calibration_closure(
            ROOT, {**observed, extra_key: "checked"}, include=_is_1a_phase01_graph
        )
    with pytest.raises(CanonicalReferenceError, match="mismatched=1"):
        assert_calibration_closure(
            ROOT, {**observed, first_gap: "checked"}, include=_is_1a_phase01_graph
        )
