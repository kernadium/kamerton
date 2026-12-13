"""Canonical NUMERICS-001 operators and raw same-call derivation traces."""

from dataclasses import dataclass
from typing import cast, final

import numpy as np

from ..data_type import (
    Float64Tensor,
    FloatTensor,
    NumericMode,
    require_numeric_mode,
    store_float_tensor,
)
from ..data_type.tensor import _store_float_tensor_bf16_ties_odd
from .numeric_trace import NumericTrace, NumericTraceRecorder, ReductionTrace, StoreTrace
from .tolerance_arithmetic import ToleranceProfile, require_tolerance_profile, tolerance_dot

__all__ = ("NumericTrace", "NumericTraceRecorder", "ReductionTrace", "StoreTrace")


@final
@dataclass(frozen=True, slots=True)
class NumericContext:
    """Bind one operation graph to its activation-store mode and optional recorder."""

    numeric_mode: NumericMode
    recorder: NumericTraceRecorder | None
    tolerance_profile: ToleranceProfile | None = None

    def __post_init__(self) -> None:
        require_numeric_mode(self.numeric_mode)
        if self.tolerance_profile is not None:
            require_tolerance_profile(self.tolerance_profile)


@final
@dataclass(frozen=True, slots=True)
class AddTraceRoute:
    """Bind one addition to its reduction and analytic-dependency trace metadata."""

    site: str
    operation_family: str
    source_sites: tuple[str, ...] | None = None


@final
@dataclass(frozen=True, slots=True)
class LinearTraceRoute:
    """Bind one linear operation to its store and optional source trace site."""

    site: str
    source_site: str | None = None


@final
@dataclass(frozen=True, slots=True)
class RmsTraceRoute:
    """Bind one RMSNorm result to its trace source and reverse-retention policy."""

    site: str
    source_site: str | None = None
    retain_cache: bool = True


def _gemm_bf16_tie_to_odd(context: NumericContext) -> bool:
    """Apply TOL-001 T_H2_gemm ties-to-odd strictly at BF16 GEMM output stores."""
    return context.numeric_mode == "bf16" and context.tolerance_profile == "T"


def _compute_operand(value: FloatTensor, context: NumericContext) -> FloatTensor:
    return store_float_tensor(value.astype(np.float64), context.numeric_mode)


def _store_activation_with_rounding(
    pre_round: Float64Tensor,
    numeric_mode: NumericMode,
    recorder: NumericTraceRecorder | None,
    site: str,
    *,
    tie_to_odd: bool,
) -> FloatTensor:
    stored = (
        _store_float_tensor_bf16_ties_odd(pre_round, numeric_mode)
        if tie_to_odd
        else store_float_tensor(pre_round, numeric_mode)
    )
    if recorder is not None:
        recorder.record_store(site, numeric_mode, pre_round, stored)
    return stored


def store_activation(
    pre_round: Float64Tensor,
    numeric_mode: NumericMode,
    recorder: NumericTraceRecorder | None,
    site: str,
) -> FloatTensor:
    """Round one activation or activation gradient at its declared operation store."""

    return _store_activation_with_rounding(
        pre_round, numeric_mode, recorder, site, tie_to_odd=False
    )


def _store_gemm_activation(
    pre_round: Float64Tensor,
    context: NumericContext,
    site: str,
) -> FloatTensor:
    return _store_activation_with_rounding(
        pre_round,
        context.numeric_mode,
        context.recorder,
        site,
        tie_to_odd=_gemm_bf16_tie_to_odd(context),
    )


def add_activations(
    left: FloatTensor,
    right: FloatTensor,
    context: NumericContext,
    route: AddTraceRoute,
) -> FloatTensor:
    """Add two stored activations in binary64 and round the declared output store."""

    left_f64 = left.astype(np.float64)
    right_f64 = right.astype(np.float64)
    pre_round = left_f64 + right_f64
    if context.recorder is not None:
        context.recorder.record_reduction(
            route.site,
            route.operation_family,
            pre_round,
            np.abs(left_f64) + np.abs(right_f64),
            2,
        )
        if route.source_sites is not None:
            for source_site in route.source_sites:
                context.recorder.record_analytic_dependency(
                    source_site, route.site, 1.0, "additive_dependency"
                )
    return store_activation(pre_round, context.numeric_mode, context.recorder, route.site)


def matrix_multiplication(
    input_tensor: FloatTensor,
    weight: FloatTensor,
    context: NumericContext,
    site: str,
    source_site: str | None = None,
) -> FloatTensor:
    """Return one NUMERICS-001 projection with rounded-in operands and a declared store."""

    compute_input = _compute_operand(input_tensor, context).astype(np.float64)
    compute_weight = _compute_operand(weight, context).astype(np.float64)
    pre_round = (
        compute_input @ np.transpose(compute_weight)
        if context.tolerance_profile in (None, "T")
        else tolerance_dot(compute_input, np.transpose(compute_weight), context.tolerance_profile)
    )
    if context.recorder is not None:
        absolute_term_sum = np.abs(compute_input) @ np.transpose(np.abs(compute_weight))
        context.recorder.record_reduction(
            site, "forward_gemm", pre_round, absolute_term_sum, compute_input.shape[1]
        )
        if source_site is not None:
            context.recorder.record_analytic_dependency(
                source_site,
                site,
                float(np.linalg.norm(compute_weight, ord=2)),
                "linear_operator_dependency",
            )
    return _store_gemm_activation(pre_round, context, site)


def matrix_backward(
    input_tensor: FloatTensor,
    weight: FloatTensor,
    output_gradient: FloatTensor,
    context: NumericContext,
    route: LinearTraceRoute,
) -> tuple[FloatTensor, FloatTensor]:
    """Return a compute-mode input gradient and an fp32 weight gradient."""

    compute_input = _compute_operand(input_tensor, context).astype(np.float64)
    compute_weight = _compute_operand(weight, context).astype(np.float64)
    compute_gradient = _compute_operand(output_gradient, context).astype(np.float64)
    if context.tolerance_profile in (None, "T"):
        input_pre_round = compute_gradient @ compute_weight
        weight_pre_round = np.transpose(compute_gradient) @ compute_input
    else:
        input_pre_round = tolerance_dot(compute_gradient, compute_weight, context.tolerance_profile)
        weight_pre_round = tolerance_dot(
            np.transpose(compute_gradient), compute_input, context.tolerance_profile
        )
    input_gradient_site = f"{route.site}.input_gradient"
    weight_gradient_site = f"{route.site}.weight_gradient"
    if context.recorder is not None:
        context.recorder.record_reduction(
            input_gradient_site,
            "backward_input_gemm",
            input_pre_round,
            np.abs(compute_gradient) @ np.abs(compute_weight),
            compute_gradient.shape[1],
        )
        context.recorder.record_reduction(
            weight_gradient_site,
            "backward_weight_gemm",
            weight_pre_round,
            np.transpose(np.abs(compute_gradient)) @ np.abs(compute_input),
            compute_gradient.shape[0],
        )
        if route.source_site is not None:
            context.recorder.record_analytic_dependency(
                route.source_site,
                input_gradient_site,
                float(np.linalg.norm(compute_weight, ord=2)),
                "linear_operator_dependency",
            )
            context.recorder.record_analytic_dependency(
                route.source_site,
                weight_gradient_site,
                float(np.linalg.norm(compute_input, ord=2)),
                "linear_operator_dependency",
            )
    input_gradient = _store_gemm_activation(input_pre_round, context, input_gradient_site)
    weight_gradient = store_activation(
        weight_pre_round, "fp32", context.recorder, weight_gradient_site
    )
    return input_gradient, weight_gradient


def dense_forward(
    input_tensor: FloatTensor,
    weight: FloatTensor,
    bias: FloatTensor,
    context: NumericContext,
    route: LinearTraceRoute,
) -> FloatTensor:
    """Return the affine output projection after its single declared operation store."""

    compute_input = _compute_operand(input_tensor, context).astype(np.float64)
    compute_weight = _compute_operand(weight, context).astype(np.float64)
    compute_bias = _compute_operand(bias, context).astype(np.float64)
    product = (
        compute_input @ np.transpose(compute_weight)
        if context.tolerance_profile in (None, "T")
        else tolerance_dot(compute_input, np.transpose(compute_weight), context.tolerance_profile)
    )
    pre_round = product + compute_bias
    if context.recorder is not None:
        absolute_term_sum = np.abs(compute_input) @ np.transpose(np.abs(compute_weight)) + np.abs(
            compute_bias
        )
        context.recorder.record_reduction(
            route.site,
            "forward_gemm",
            pre_round,
            absolute_term_sum,
            compute_input.shape[1] + 1,
        )
        if route.source_site is not None:
            context.recorder.record_analytic_dependency(
                route.source_site,
                route.site,
                float(np.linalg.norm(compute_weight, ord=2)),
                "linear_operator_dependency",
            )
    return _store_gemm_activation(pre_round, context, route.site)


@final
@dataclass(frozen=True, slots=True)
class DenseBackwardResult:
    """Carry the GRAPH-001 input, weight, and bias gradients of an affine projection."""

    input_gradient: FloatTensor
    weight_gradient: FloatTensor
    bias_gradient: FloatTensor


def dense_backward(
    input_tensor: FloatTensor,
    weight: FloatTensor,
    output_gradient: FloatTensor,
    context: NumericContext,
    route: LinearTraceRoute,
) -> DenseBackwardResult:
    """Return the mixed-store reverse result for an affine projection."""

    input_gradient, weight_gradient = matrix_backward(
        input_tensor,
        weight,
        output_gradient,
        context,
        route,
    )
    compute_gradient = _compute_operand(output_gradient, context).astype(np.float64)
    bias_pre_round = cast(Float64Tensor, np.sum(compute_gradient, axis=0, dtype=np.float64))
    if context.recorder is not None:
        context.recorder.record_reduction(
            f"{route.site}.bias_gradient",
            "bias_gradient",
            bias_pre_round,
            cast(Float64Tensor, np.sum(np.abs(compute_gradient), axis=0, dtype=np.float64)),
            compute_gradient.shape[0],
        )
        if route.source_site is not None:
            context.recorder.record_analytic_dependency(
                route.source_site,
                f"{route.site}.bias_gradient",
                float(np.sqrt(compute_gradient.shape[0])),
                "row_sum_dependency",
            )
    bias_gradient = store_activation(
        bias_pre_round, "fp32", context.recorder, f"{route.site}.bias_gradient"
    )
    return DenseBackwardResult(input_gradient, weight_gradient, bias_gradient)
