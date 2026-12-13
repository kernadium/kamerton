"""TOL-001 comparison predicates over authenticated graph tensor payloads."""

from collections.abc import Mapping
from typing import NotRequired, TypedDict, Unpack, cast

import numpy as np
from numpy.typing import NDArray

from ..data_type import Float64Tensor, immutable_float64_tensor
from ..data_type.bfloat16 import float64_from_bfloat16_bits
from ..errors import CanonicalReferenceError
from .elementary_envelope import ElementaryEnvelopeCatalog
from .tolerance_asset_codec import encode_tolerance_asset, tolerance_asset_sha256
from .tolerance_asset_records import ComparisonToleranceAsset, GraphPhaseToleranceAsset
from .tolerance_asset_validation import validate_tolerance_asset
from .tolerance_calibration import (
    CalibratedToleranceScope,
    calibrated_tensor_diagnostic,
    resolve_calibrated_comparisons,
)
from .tolerance_elementwise import ElementwiseViolation
from .tolerance_numeric import (
    ComparisonNoEvidence,
    NumericComparisonDiagnostic,
    ToleranceComparisonVerdict,
    gross_error_diagnostic,
    numeric_comparison_diagnostic,
)
from .tolerance_resolution import (
    ElementaryRouteBinding,
    NoEvidence,
    resolve_effective_absolute_bounds,
)

type GraphComparisonTensor = NDArray[np.float32] | NDArray[np.uint16]
type ToleranceComparisonResult = ToleranceComparisonVerdict | ComparisonNoEvidence


class _GraphComparisonArguments(TypedDict):
    asset: GraphPhaseToleranceAsset
    golden_tensors: Mapping[str, GraphComparisonTensor]
    candidate_tensors: Mapping[str, GraphComparisonTensor]
    route_bindings: tuple[ElementaryRouteBinding, ...]
    envelope_catalog: ElementaryEnvelopeCatalog
    calibrated_scope: NotRequired[CalibratedToleranceScope | None]


def _no_evidence(reason_id: str, details: tuple[str, ...]) -> ComparisonNoEvidence:
    return ComparisonNoEvidence(status="no_evidence", reason_id=reason_id, detail_ids=details)


def _mapping_closure(
    value: object, expected_ids: tuple[str, ...], role: str
) -> tuple[Mapping[str, object] | None, tuple[str, ...]]:
    if not isinstance(value, Mapping):
        return None, (f"{role}:not_a_mapping",)
    mapping = cast(Mapping[str, object], value)
    observed = tuple(mapping)
    if any(type(item) is not str for item in observed):
        return None, (f"{role}:non_string_id",)
    expected = frozenset(expected_ids)
    observed_set = frozenset(observed)
    details = (
        *(f"{role}:missing:{item}" for item in expected_ids if item not in observed_set),
        *(f"{role}:extra:{item}" for item in observed if item not in expected),
    )
    return mapping, details


def _tensor_contract_problem(
    value: object, comparison: ComparisonToleranceAsset, role: str
) -> str | None:
    expected_dtype = np.dtype(np.uint16 if comparison.numeric_mode == "bf16" else np.float32)
    if type(value) is not np.ndarray:
        return f"{role}:{comparison.comparison_id}:not_a_tensor"
    tensor = cast(np.ndarray[tuple[int, ...], np.dtype[np.generic]], value)
    if tensor.dtype != expected_dtype or tensor.shape != comparison.shape or tensor.size == 0:
        return f"{role}:{comparison.comparison_id}:dtype_or_shape"
    return None


def _decode_graph_tensor(
    value: object, comparison: ComparisonToleranceAsset
) -> tuple[Float64Tensor, NDArray[np.uint16] | None]:
    tensor = cast(np.ndarray[tuple[int, ...], np.dtype[np.generic]], value)
    if comparison.numeric_mode == "fp32":
        return immutable_float64_tensor(tensor.astype(np.float64)), None
    codes = cast(NDArray[np.uint16], tensor)
    decoded = np.fromiter(
        (float64_from_bfloat16_bits(int(item)) for item in codes.reshape(-1)),
        dtype=np.float64,
        count=codes.size,
    ).reshape(codes.shape)
    return immutable_float64_tensor(decoded), codes


def _gross_errors_or_no_evidence(
    asset: GraphPhaseToleranceAsset,
    golden: Mapping[str, object],
    candidate: Mapping[str, object],
    refusal: NoEvidence,
    *,
    flushes_subnormals: bool = False,
) -> ToleranceComparisonResult:
    failures: list[NumericComparisonDiagnostic] = []
    for comparison in asset.comparisons:
        cid = comparison.comparison_id
        golden_values, _ = _decode_graph_tensor(golden[cid], comparison)
        if not bool(np.isfinite(golden_values).all()):
            raise CanonicalReferenceError("authenticated golden graph tensor must be finite")
        candidate_values, _ = _decode_graph_tensor(candidate[cid], comparison)
        gross = gross_error_diagnostic(
            cid, golden_values, candidate_values, flushes_subnormals=flushes_subnormals
        )
        if gross is not None:
            failures.append(gross)
    if failures:
        return ToleranceComparisonVerdict(
            status="fail", comparisons=tuple(failures), exact_failure_reason_ids=()
        )
    return _no_evidence(refusal.reason_id, refusal.unresolved_requirement_ids)


def compare_graph_phase_tensors(
    **arguments: Unpack[_GraphComparisonArguments],
) -> ToleranceComparisonResult:
    """Compare every graph role after mechanically resolving all route slots."""

    asset = arguments["asset"]
    validate_tolerance_asset(asset)
    comparison_ids = tuple(item.comparison_id for item in asset.comparisons)
    golden, golden_details = _mapping_closure(arguments["golden_tensors"], comparison_ids, "golden")
    candidate, candidate_details = _mapping_closure(
        arguments["candidate_tensors"], comparison_ids, "candidate"
    )
    if golden_details or candidate_details or golden is None or candidate is None:
        return _no_evidence("comparison_role_closure", (*golden_details, *candidate_details))
    contract_problems = _graph_contract_problems(asset, golden, candidate)
    if contract_problems:
        return _no_evidence("comparison_tensor_contract", tuple(contract_problems))
    scope = arguments.get("calibrated_scope")
    flushes_subnormals = False if scope is None else scope.flushes_subnormals
    calibrated = resolve_calibrated_comparisons(
        scope,
        tuple(("graph", name) for name in comparison_ids),
        tolerance_asset_sha256(encode_tolerance_asset(asset)),
    )
    if type(calibrated) is NoEvidence:
        return _gross_errors_or_no_evidence(
            asset, golden, candidate, calibrated, flushes_subnormals=flushes_subnormals
        )
    resolution = (
        None
        if all(calibrated.values())
        else resolve_effective_absolute_bounds(
            concrete_absolute_floors={
                item.comparison_id: item.concrete_absolute_floor for item in asset.comparisons
            },
            requirements=asset.route_envelope_requirements,
            bindings=arguments["route_bindings"],
            catalog=arguments["envelope_catalog"],
        )
    )
    if type(resolution) is NoEvidence:
        return _gross_errors_or_no_evidence(
            asset, golden, candidate, resolution, flushes_subnormals=flushes_subnormals
        )
    diagnostics: list[NumericComparisonDiagnostic] = []
    for comparison in asset.comparisons:
        cid = comparison.comparison_id
        golden_values, golden_codes = _decode_graph_tensor(golden[cid], comparison)
        if not bool(np.isfinite(golden_values).all()):
            raise CanonicalReferenceError("authenticated golden graph tensor must be finite")
        candidate_values, candidate_codes = _decode_graph_tensor(candidate[cid], comparison)
        calibrated_role = calibrated[cid]
        diagnostic: NumericComparisonDiagnostic | NoEvidence
        if calibrated_role is not None:
            diagnostic = calibrated_tensor_diagnostic(
                calibrated_role,
                (golden_values, golden_codes),
                candidate_values,
                candidate_bf16_codes=candidate_codes,
                owning_asset=asset,
            )
        else:
            assert resolution is not None
            diagnostic = numeric_comparison_diagnostic(
                comparison_id=cid,
                golden=golden_values,
                candidate=candidate_values,
                absolute_limit=resolution.effective_absolute_floors[cid],
                relative_accumulation_limit=comparison.relative_accumulation_limit,
                golden_bf16_codes=golden_codes,
                candidate_bf16_codes=candidate_codes,
                comparison_asset=comparison if golden_codes is not None else None,
                flushes_subnormals=flushes_subnormals,
            )
        if type(diagnostic) is NoEvidence:
            return _no_evidence(diagnostic.reason_id, diagnostic.unresolved_requirement_ids)
        diagnostics.append(diagnostic)
    return ToleranceComparisonVerdict(
        status="pass" if all(item.passed for item in diagnostics) else "fail",
        comparisons=tuple(diagnostics),
        exact_failure_reason_ids=(),
    )


def _graph_contract_problems(
    asset: GraphPhaseToleranceAsset,
    golden: Mapping[str, object],
    candidate: Mapping[str, object],
) -> tuple[str, ...]:
    problems = []
    for comparison in asset.comparisons:
        for role, tensors in (("golden", golden), ("candidate", candidate)):
            problem = _tensor_contract_problem(tensors[comparison.comparison_id], comparison, role)
            if problem is not None:
                problems.append(problem)
    return tuple(problems)


__all__ = [
    "ComparisonNoEvidence",
    "ElementwiseViolation",
    "GraphComparisonTensor",
    "NumericComparisonDiagnostic",
    "ToleranceComparisonResult",
    "ToleranceComparisonVerdict",
    "compare_graph_phase_tensors",
    "gross_error_diagnostic",
    "numeric_comparison_diagnostic",
]
