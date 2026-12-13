"""Shared numerical judge predicates for normwise, element-wise, row, and calibrated comparisons."""

import math
from dataclasses import dataclass, replace
from typing import Literal, NotRequired, TypedDict, TypeGuard, Unpack, final

import numpy as np
from numpy.typing import NDArray

from ..data_type import Float64Tensor, immutable_float64_tensor
from ..errors import CanonicalReferenceError
from .gradient_row_tolerance import GradientRowAllowance, GradientRowDiagnostic
from .norm2 import (
    _ordered_bf16_code,
    maximum_finite_relative_error,
    norm2_is_covered,
    require_empirical_center_consistency,
    scaled_rms_norm,
    upper_bound_norm2,
    upper_bound_product,
)
from .tolerance_asset_records import ComparisonToleranceAsset
from .tolerance_elementwise import (
    ElementwiseViolation,
    apply_bf16_subnormal_flush,
    apply_subnormal_flush,
    evaluate_elementwise_checks,
)

type _NormwiseDiagnostics = tuple[
    bool,
    Float64Tensor,
    float,
    bool,
    float,
    float,
    int | None,
]
type _Bfloat16ViolationContext = tuple[
    int | None,
    int | None,
    NDArray[np.uint16] | None,
    NDArray[np.uint16] | None,
]


class _NumericComparisonArguments(TypedDict):
    comparison_id: str
    golden: Float64Tensor
    candidate: Float64Tensor
    absolute_limit: float
    relative_accumulation_limit: float | None
    golden_bf16_codes: NotRequired[NDArray[np.uint16] | None]
    candidate_bf16_codes: NotRequired[NDArray[np.uint16] | None]
    comparison_asset: NotRequired[ComparisonToleranceAsset | None]
    max_abs_limit: NotRequired[float | None]
    flushes_subnormals: NotRequired[bool]
    _empirical_rms: NotRequired[bool]
    _canonical_values: NotRequired[Float64Tensor]
    _empirical_permitted_count: NotRequired[int | None]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ComparisonNoEvidence:
    """Return a typed refusal when required comparison evidence is incomplete."""

    status: Literal["no_evidence"]
    reason_id: str
    detail_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class NumericComparisonDiagnostic:
    """Retain one primary normwise verdict and its required diagnostics."""

    comparison_id: str
    passed: bool
    reference_norm: float
    error_norm: float
    absolute_limit: float
    relative_limit: float | None
    effective_limit: float
    maximum_absolute_error: float
    maximum_finite_relative_error: float | None
    first_violating_flat_index: int | None
    bf16_mismatch_count: int | None
    bf16_permitted_mismatch_count: int | None
    maximum_nonexempt_bf16_code_distance: int | None
    failure_reason_ids: tuple[str, ...]
    max_abs_limit: float | None = None
    elementwise_violation: ElementwiseViolation | None = None

    @staticmethod
    def is_gradient_row_diagnostic(value: object) -> bool:
        return type(value) is GradientRowComparisonDiagnostic

    @staticmethod
    def is_elementwise_violation(value: object) -> TypeGuard[ElementwiseViolation]:
        return type(value) is ElementwiseViolation


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class GradientRowComparisonDiagnostic(NumericComparisonDiagnostic):
    """Preserve the original complete tensor diagnostic and every additional row result."""

    whole_tensor: NumericComparisonDiagnostic
    row_comparisons: tuple[GradientRowDiagnostic, ...]
    discrimination_status: Literal["controls_met"]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ToleranceComparisonVerdict:
    """Carry independent per-role results without a rescuing global aggregate."""

    status: Literal["pass", "fail"]
    comparisons: tuple[NumericComparisonDiagnostic, ...]
    exact_failure_reason_ids: tuple[str, ...]


def _comparison_limits(
    comparison_id: str,
    golden: Float64Tensor,
    absolute_limit: float,
    relative_accumulation_limit: float | None,
    arguments: _NumericComparisonArguments,
) -> tuple[float, float | None, float]:
    empirical_rms = arguments.get("_empirical_rms", False)
    if type(empirical_rms) is not bool or (
        empirical_rms and relative_accumulation_limit is not None
    ):
        raise CanonicalReferenceError("private RMS requires explicit bool and absolute RMS limit")
    if empirical_rms and (not math.isfinite(absolute_limit) or absolute_limit < 0.0):
        raise CanonicalReferenceError("private RMS limit must be finite and nonnegative")
    if empirical_rms:
        require_empirical_center_consistency(
            arguments.get("_canonical_values"), golden, comparison_id
        )
    norm = scaled_rms_norm if empirical_rms else upper_bound_norm2
    reference_norm = norm(golden, f"{comparison_id} reference")
    relative_limit = (
        None
        if relative_accumulation_limit is None
        else upper_bound_product(
            relative_accumulation_limit,
            reference_norm,
            f"{comparison_id} relative limit",
        )
    )
    effective_limit = (
        absolute_limit if relative_limit is None else max(absolute_limit, relative_limit)
    )
    return reference_norm, relative_limit, effective_limit


def normwise_diagnostics(
    comparison_id: str,
    golden: Float64Tensor,
    candidate: Float64Tensor,
    effective_limit: float,
    empirical_rms: bool = False,
) -> _NormwiseDiagnostics:
    """Evaluate the existing normwise predicates shared by whole tensors and logical rows."""
    if empirical_rms and (
        candidate.dtype != np.dtype(np.float64) or candidate.shape != golden.shape
    ):
        raise CanonicalReferenceError("private RMS candidate dtype and shape must match baseline")
    finite_candidate = bool(np.isfinite(candidate).all())
    if not finite_candidate:
        absolute_error = immutable_float64_tensor(np.full(golden.shape, math.inf, dtype=np.float64))
        nonfinite_index = int(np.flatnonzero(~np.isfinite(candidate).reshape(-1))[0])
        return False, absolute_error, math.inf, False, math.inf, math.inf, nonfinite_index
    signed_error = candidate - golden
    absolute_error = immutable_float64_tensor(np.abs(signed_error))
    norm = scaled_rms_norm if empirical_rms else upper_bound_norm2
    error_norm = norm(absolute_error, f"{comparison_id} error")
    normwise_passed = (
        error_norm <= effective_limit
        if empirical_rms
        else norm2_is_covered(effective_limit, absolute_error, f"{comparison_id} error")
    )
    return (
        True,
        absolute_error,
        error_norm,
        normwise_passed,
        float(np.max(absolute_error)),
        maximum_finite_relative_error(golden, absolute_error),
        None,
    )


def _bf16_diagnostics(
    comparison: ComparisonToleranceAsset,
    golden_codes: NDArray[np.uint16],
    candidate_codes: NDArray[np.uint16],
    empirical_count: int | None = None,
) -> tuple[int, int, int, int | None, tuple[str, ...]]:
    gate = comparison.bfloat16_discrete_gate
    if gate is None:
        raise CanonicalReferenceError("bf16 comparison lacks its discrete gate")
    permitted = gate.permitted_count if empirical_count is None else empirical_count
    if type(permitted) is not int or permitted < gate.permitted_count:
        raise CanonicalReferenceError("empirical bf16 count lacks analytic discrimination")
    golden_flat = golden_codes.reshape(-1)
    candidate_flat = candidate_codes.reshape(-1)
    mismatch = golden_flat != candidate_flat
    mismatch_count = int(np.count_nonzero(mismatch))
    exempt = frozenset(comparison.cancellation_exempt_flat_indices)
    maximum_distance = 0
    first_rail_violation: int | None = None
    for index, (golden, candidate) in enumerate(zip(golden_flat, candidate_flat, strict=True)):
        if index in exempt:
            continue
        distance = abs(_ordered_bf16_code(int(candidate)) - _ordered_bf16_code(int(golden)))
        maximum_distance = max(maximum_distance, distance)
        if distance > gate.maximum_non_exempt_code_distance and first_rail_violation is None:
            first_rail_violation = index
    failures = (
        *(("bf16_mismatch_count",) if mismatch_count > permitted else ()),
        *(("bf16_non_exempt_code_distance",) if first_rail_violation is not None else ()),
    )
    return (
        mismatch_count,
        permitted,
        maximum_distance,
        first_rail_violation,
        failures,
    )


def _first_violating_index(
    nonfinite_index: int | None,
    rail_index: int | None,
    normwise_index: int | None,
    elementwise_index: int | None,
    bf16_context: _Bfloat16ViolationContext,
) -> int | None:
    for candidate_index in (nonfinite_index, rail_index, normwise_index, elementwise_index):
        if candidate_index is not None:
            return candidate_index
    bf16_mismatch_count, bf16_permitted_count, golden_codes, candidate_codes = bf16_context
    if bf16_mismatch_count is None or bf16_mismatch_count <= (bf16_permitted_count or 0):
        return None
    assert golden_codes is not None and candidate_codes is not None
    return int(np.flatnonzero((golden_codes != candidate_codes).reshape(-1))[0])


def _comparison_failures(
    arguments: _NumericComparisonArguments,
    finite_candidate: bool,
    normwise_passed: bool,
    elementwise_reasons: tuple[str, ...],
    bf16_failures: tuple[str, ...],
) -> tuple[str, ...]:
    zero_mutation = (
        arguments.get("_empirical_rms", False)
        and not bool(np.any(arguments["golden"]))
        and bool(np.any(arguments["candidate"]))
    )
    return (
        *(("nonfinite_candidate",) if not finite_candidate else ()),
        *(("normwise_limit",) if finite_candidate and not normwise_passed else ()),
        *elementwise_reasons,
        *(("exact_zero",) if zero_mutation else ()),
        *bf16_failures,
    )


def numeric_comparison_diagnostic(
    **arguments: Unpack[_NumericComparisonArguments],
) -> NumericComparisonDiagnostic:
    """Apply finite normwise, optional per-element L_inf, subnormal, and bf16 discrete gates."""
    comparison_id = arguments["comparison_id"]
    golden, candidate = arguments["golden"], arguments["candidate"]
    absolute_limit = arguments["absolute_limit"]
    relative_accumulation_limit = arguments["relative_accumulation_limit"]
    empirical_rms = arguments.get("_empirical_rms", False)
    if arguments.get("_empirical_permitted_count") is not None and not empirical_rms:
        raise CanonicalReferenceError("empirical count requires selected RMS comparison")
    reference_norm, relative_limit, effective_limit = _comparison_limits(
        comparison_id, golden, absolute_limit, relative_accumulation_limit, arguments
    )
    flushes_subnormals = arguments.get("flushes_subnormals", False)
    adjusted = apply_subnormal_flush(golden, candidate, flushes_subnormals=flushes_subnormals)
    finite, abs_error, error_norm, normwise_ok, max_abs, max_rel, nonfinite = normwise_diagnostics(
        comparison_id, golden, adjusted, effective_limit, empirical_rms
    )
    elementwise = evaluate_elementwise_checks(
        golden,
        candidate,
        abs_error,
        max_abs_limit=arguments.get("max_abs_limit"),
        flushes_subnormals=flushes_subnormals,
    )
    bf16_count = bf16_permitted = max_code = rail_index = None
    bf16_failures: tuple[str, ...] = ()
    golden_codes, candidate_codes = (
        arguments.get("golden_bf16_codes"),
        arguments.get("candidate_bf16_codes"),
    )
    adjusted_codes: NDArray[np.uint16] | None = None
    if golden_codes is not None or candidate_codes is not None:
        asset = arguments.get("comparison_asset")
        if golden_codes is None or candidate_codes is None or asset is None:
            raise CanonicalReferenceError(
                "bf16 diagnostics require both code tensors and their asset"
            )
        adjusted_codes = apply_bf16_subnormal_flush(
            golden_codes, candidate_codes, flushes_subnormals=flushes_subnormals
        )
        bf16_count, bf16_permitted, max_code, rail_index, bf16_failures = _bf16_diagnostics(
            asset, golden_codes, adjusted_codes, arguments.get("_empirical_permitted_count")
        )
    failures = _comparison_failures(
        arguments, finite, normwise_ok, elementwise.failure_reason_ids, bf16_failures
    )
    first_violation = _first_violating_index(
        nonfinite,
        rail_index,
        None if normwise_ok and "exact_zero" not in failures else int(np.argmax(abs_error)),
        None if elementwise.violation is None else elementwise.violation.flat_index,
        (bf16_count, bf16_permitted, golden_codes, adjusted_codes),
    )
    return NumericComparisonDiagnostic(
        comparison_id=comparison_id,
        passed=not failures,
        reference_norm=reference_norm,
        error_norm=error_norm,
        absolute_limit=absolute_limit,
        relative_limit=relative_limit,
        effective_limit=effective_limit,
        maximum_absolute_error=max_abs,
        maximum_finite_relative_error=(
            None if empirical_rms and not bool(np.any(golden)) else max_rel
        ),
        first_violating_flat_index=first_violation,
        bf16_mismatch_count=bf16_count,
        bf16_permitted_mismatch_count=bf16_permitted,
        maximum_nonexempt_bf16_code_distance=max_code,
        failure_reason_ids=failures,
        max_abs_limit=elementwise.max_abs_limit,
        elementwise_violation=elementwise.violation,
    )


_MATRIX_RANK = 2
_PROFILE_COUNT = 4
_PROFILE_MARGIN = 1.10
_RELATIVE_FP32_FLOOR = 1.3e-6
_GROSS_ERROR_RELATIVE_LIMIT = 0.25
_GROSS_FAILURE_REASONS = frozenset({"nonfinite_candidate", "normwise_limit", "exact_zero"})


def gross_error_diagnostic(
    comparison_id: str,
    golden: Float64Tensor,
    candidate: Float64Tensor,
    *,
    flushes_subnormals: bool = False,
) -> NumericComparisonDiagnostic | None:
    """Reject gross errors before returning NoEvidence; never emit PASS on a no-evidence role."""
    limit = _GROSS_ERROR_RELATIVE_LIMIT * scaled_rms_norm(golden, f"{comparison_id} reference")
    diagnostic = numeric_comparison_diagnostic(
        comparison_id=comparison_id,
        golden=golden,
        candidate=candidate,
        absolute_limit=limit,
        relative_accumulation_limit=None,
        flushes_subnormals=flushes_subnormals,
        _empirical_rms=True,
        _canonical_values=golden,
    )
    if diagnostic.passed or not _GROSS_FAILURE_REASONS.intersection(diagnostic.failure_reason_ids):
        return None
    return replace(
        diagnostic,
        failure_reason_ids=(*diagnostic.failure_reason_ids, "gross_error_on_no_evidence"),
    )


def _matrix(value: Float64Tensor, role: str, *, finite: bool) -> None:
    if (
        type(value) is not np.ndarray
        or value.dtype != np.dtype(np.float64)
        or value.ndim != _MATRIX_RANK
        or value.size == 0
        or (finite and not bool(np.isfinite(value).all()))
    ):
        raise CanonicalReferenceError(f"gradient-row {role} must be a nonempty binary64 matrix")


def _rms(value: Float64Tensor) -> float:
    return scaled_rms_norm(immutable_float64_tensor(value), "gradient logical row")


def derive_gradient_row_allowances(
    center: Float64Tensor,
    profiles: tuple[Float64Tensor, ...],
    *,
    expected_profile_count: int = _PROFILE_COUNT,
) -> tuple[GradientRowAllowance, ...]:
    """Use only the designated center and the preregistered lawful A/P/F/T stores."""
    _matrix(center, "center", finite=True)
    if (
        type(expected_profile_count) is not int
        or expected_profile_count < 1
        or type(profiles) is not tuple
        or len(profiles) != expected_profile_count
    ):
        raise CanonicalReferenceError("gradient rows require the complete A/P/F/T profile tuple")
    for profile in profiles:
        _matrix(profile, "profile", finite=True)
        if profile.shape != center.shape:
            raise CanonicalReferenceError("gradient-row profile shape differs from its center")
    result = []
    for index in range(center.shape[0]):
        reference = _rms(center[index])
        distance = max(_rms(profile[index] - center[index]) for profile in profiles)
        floor = _RELATIVE_FP32_FLOOR * reference
        result.append(
            GradientRowAllowance(
                row_index=index,
                element_count=center.shape[1],
                reference_rms=reference,
                maximum_profile_rms_error=distance,
                storage_floor=floor,
                limit=max(_PROFILE_MARGIN * distance, floor),
            )
        )
    return tuple(result)


def _require_allowance(allowance: GradientRowAllowance, index: int, center: Float64Tensor) -> None:
    if type(allowance) is not GradientRowAllowance:
        raise CanonicalReferenceError("gradient-row allowance must use its exact record type")
    values = (
        allowance.reference_rms,
        allowance.maximum_profile_rms_error,
        allowance.storage_floor,
        allowance.limit,
    )
    if any(type(value) is not float or not math.isfinite(value) or value < 0 for value in values):
        raise CanonicalReferenceError("gradient-row bounds must be finite nonnegative binary64")
    if (
        type(allowance.row_index) is not int
        or allowance.row_index != index
        or type(allowance.element_count) is not int
        or allowance.element_count != center.shape[1]
        or allowance.reference_rms != _rms(center[index])
        or allowance.storage_floor != _RELATIVE_FP32_FLOOR * allowance.reference_rms
        or allowance.limit
        != max(_PROFILE_MARGIN * allowance.maximum_profile_rms_error, allowance.storage_floor)
    ):
        raise CanonicalReferenceError("gradient-row coverage, center or fixed formula differs")


def compare_gradient_rows(
    center: Float64Tensor,
    candidate: Float64Tensor,
    allowances: tuple[GradientRowAllowance, ...],
    *,
    flushes_subnormals: bool = False,
) -> tuple[GradientRowDiagnostic, ...]:
    """Apply the existing RMS component to every fixed row, not recursive exact-zero rules."""
    _matrix(center, "center", finite=True)
    _matrix(candidate, "candidate", finite=False)
    if (
        candidate.shape != center.shape
        or type(allowances) is not tuple
        or len(allowances) != center.shape[0]
    ):
        raise CanonicalReferenceError("gradient-row candidate or complete coverage differs")
    adjusted = apply_subnormal_flush(center, candidate, flushes_subnormals=flushes_subnormals)
    result = []
    for index, allowance in enumerate(allowances):
        _require_allowance(allowance, index, center)
        row = normwise_diagnostics(
            "below_head_gradient_row",
            center[index],
            adjusted[index],
            allowance.limit,
            empirical_rms=True,
        )
        result.append(
            GradientRowDiagnostic(
                allowance=allowance,
                error_rms=row[2] if row[0] else None,
                passed=bool(row[0] and row[3]),
            )
        )
    return tuple(result)


def require_gradient_rows(
    diagnostic: NumericComparisonDiagnostic, rows: tuple[GradientRowDiagnostic, ...]
) -> NumericComparisonDiagnostic:
    """Compose the extra predicate without turning a failed whole-matrix check into success."""
    if not rows:
        raise CanonicalReferenceError("gradient-row diagnostic coverage must not be empty")
    if all(row.passed for row in rows):
        return diagnostic
    first = next(row for row in rows if not row.passed)
    return replace(
        diagnostic,
        passed=False,
        failure_reason_ids=(*diagnostic.failure_reason_ids, "below_head_gradient_row"),
        first_violating_flat_index=(
            diagnostic.first_violating_flat_index
            if diagnostic.first_violating_flat_index is not None
            else first.allowance.row_index * first.allowance.element_count
        ),
    )
