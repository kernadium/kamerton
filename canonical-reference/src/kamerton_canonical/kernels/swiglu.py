"""Compound raw-gate SwiGLU operations with one store per declared graph output."""

from dataclasses import dataclass
from typing import final

import numpy as np

from ..data_type import FloatTensor, require_finite, store_float_tensor
from ..errors import CanonicalReferenceError
from .graph_elementary import record_sigmoid_route_dependencies, sigmoid
from .operators import NumericContext, store_activation

_MATRIX_RANK = 2


@final
@dataclass(frozen=True, slots=True)
class SwiGLUBackwardResult:
    """Carry the two fresh gradients published by compound SwiGLU reverse evaluation."""

    up_projection_gradient: FloatTensor
    gate_gradient: FloatTensor


@final
@dataclass(frozen=True, slots=True)
class SwiGLUTraceRoute:
    """Bind one compound SwiGLU invocation to its graph prefix and upstream reverse site."""

    prefix: str
    result_gradient_source_site: str | None = None


def _matching_operands(role: str, *values: FloatTensor) -> tuple[FloatTensor, ...]:
    shape: tuple[int, ...] | None = None
    for value in values:
        if (
            type(value) is not np.ndarray
            or value.dtype != np.dtype(np.float32)
            or value.ndim != _MATRIX_RANK
            or any(dimension == 0 for dimension in value.shape)
        ):
            raise CanonicalReferenceError(
                f"{role} operands must be nonempty rank-two binary32 tensors"
            )
        if shape is None:
            shape = value.shape
        elif value.shape != shape:
            raise CanonicalReferenceError(f"{role} operand shapes must match exactly")
        require_finite(value, f"{role} operand")
    return values


def _compute_operand(value: FloatTensor, context: NumericContext) -> FloatTensor:
    return store_float_tensor(value.astype(np.float64), context.numeric_mode)


def swiglu_forward(
    up_projection: FloatTensor,
    gate_projection: FloatTensor,
    context: NumericContext,
    route: SwiGLUTraceRoute,
) -> FloatTensor:
    """Evaluate raw-gate SwiGLU and store only the compound gated activation."""

    checked_up, checked_gate = _matching_operands("SwiGLU forward", up_projection, gate_projection)
    compute_up = _compute_operand(checked_up, context)
    compute_gate = _compute_operand(checked_gate, context)
    up_f64 = compute_up.astype(np.float64)
    gate_f64 = compute_gate.astype(np.float64)
    prefix = route.prefix
    sigmoid_gate = sigmoid(compute_gate, context.recorder, f"{prefix}.sigmoid_gate")
    silu_gate = gate_f64 * sigmoid_gate
    gated_activation = store_activation(
        up_f64 * silu_gate,
        context.numeric_mode,
        context.recorder,
        f"{prefix}.gated_activation",
    )
    if context.recorder is not None:
        silu_derivative = sigmoid_gate + gate_f64 * sigmoid_gate * (1.0 - sigmoid_gate)
        context.recorder.record_analytic_dependency(
            f"{prefix}.up_projection",
            f"{prefix}.gated_activation",
            float(np.max(np.abs(silu_gate))),
            "product_dependency",
        )
        context.recorder.record_analytic_dependency(
            f"{prefix}.gate_projection",
            f"{prefix}.gated_activation",
            float(np.max(np.abs(up_f64 * silu_derivative))),
            "silu_derivative_dependency",
        )
        record_sigmoid_route_dependencies(
            context.recorder,
            f"{prefix}.sigmoid_gate",
            f"{prefix}.gated_activation",
            (gate_f64, sigmoid_gate, up_f64 * gate_f64),
        )
    return gated_activation


def swiglu_backward(
    up_projection: FloatTensor,
    gate_projection: FloatTensor,
    result_gradient: FloatTensor,
    context: NumericContext,
    route: SwiGLUTraceRoute,
) -> SwiGLUBackwardResult:
    """Evaluate both raw-gate SwiGLU gradients with one final store for each result."""

    checked_up, checked_gate, checked_gradient = _matching_operands(
        "SwiGLU backward", up_projection, gate_projection, result_gradient
    )
    compute_up = _compute_operand(checked_up, context)
    compute_gate = _compute_operand(checked_gate, context)
    compute_gradient = _compute_operand(checked_gradient, context)
    up_f64 = compute_up.astype(np.float64)
    gate_f64 = compute_gate.astype(np.float64)
    gradient_f64 = compute_gradient.astype(np.float64)
    prefix = route.prefix
    sigmoid_gate = sigmoid(compute_gate, context.recorder, f"{prefix}.sigmoid_gate")
    silu_gate = gate_f64 * sigmoid_gate
    silu_derivative = sigmoid_gate + gate_f64 * sigmoid_gate * (1.0 - sigmoid_gate)
    up_gradient = store_activation(
        gradient_f64 * silu_gate,
        context.numeric_mode,
        context.recorder,
        f"{prefix}.up_gradient",
    )
    gate_gradient = store_activation(
        gradient_f64 * up_f64 * silu_derivative,
        context.numeric_mode,
        context.recorder,
        f"{prefix}.gate_gradient",
    )
    if context.recorder is not None:
        if route.result_gradient_source_site is not None:
            context.recorder.record_analytic_dependency(
                route.result_gradient_source_site,
                f"{prefix}.up_gradient",
                float(np.max(np.abs(silu_gate))),
                "product_dependency",
            )
            context.recorder.record_analytic_dependency(
                route.result_gradient_source_site,
                f"{prefix}.gate_gradient",
                float(np.max(np.abs(up_f64 * silu_derivative))),
                "silu_backward_dependency",
            )
        record_sigmoid_route_dependencies(
            context.recorder,
            f"{prefix}.sigmoid_gate",
            f"{prefix}.up_gradient",
            (gate_f64, sigmoid_gate, gradient_f64 * gate_f64),
        )
        record_sigmoid_route_dependencies(
            context.recorder,
            f"{prefix}.sigmoid_gate",
            f"{prefix}.gate_gradient",
            (
                gate_f64,
                sigmoid_gate,
                gradient_f64 * up_f64 * (1.0 + gate_f64 * (1.0 - 2.0 * sigmoid_gate)),
            ),
        )
    return SwiGLUBackwardResult(up_gradient, gate_gradient)
