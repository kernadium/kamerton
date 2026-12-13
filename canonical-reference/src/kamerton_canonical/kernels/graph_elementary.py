"""Branch-stable GRAPH-001 elementary routes and RMS normalization."""

from dataclasses import dataclass
from typing import cast, final

import numpy as np

from ..data_type import (
    Float64Tensor,
    FloatTensor,
    immutable_float64_tensor,
    immutable_float_tensor,
    store_float_tensor,
)
from .graph_sigmoid import record_sigmoid_route_dependencies, sigmoid
from .numeric_trace import ElementaryFunctionFamily, ElementaryFunctionTrace, NumericTraceRecorder
from .operators import NumericContext, RmsTraceRoute, store_activation
from .tolerance_arithmetic import tolerance_rms_backward, tolerance_rms_forward

__all__ = (
    "RmsCache",
    "record_sigmoid_route_dependencies",
    "rms_norm",
    "rms_norm_backward",
    "sigmoid",
)


def _compute_operand(value: FloatTensor, context: NumericContext) -> FloatTensor:
    return store_float_tensor(value.astype(np.float64), context.numeric_mode)


def _record_elementary(
    recorder: NumericTraceRecorder,
    site: str,
    family: ElementaryFunctionFamily,
    arguments: tuple[Float64Tensor, ...],
    result: Float64Tensor,
) -> None:
    recorder.record_elementary_function(
        ElementaryFunctionTrace(site, family, arguments, result, result.shape, None)
    )


@final
@dataclass(frozen=True, slots=True)
class RmsCache:
    """Record the rounded operands and wide statistic retained for RMSNorm reverse evaluation."""

    residual_stream: FloatTensor
    scale: FloatTensor
    inverse_root_mean_square: Float64Tensor


@dataclass(frozen=True, slots=True)
class _RmsForwardValues:
    compute_operands: tuple[FloatTensor, FloatTensor]
    residual_f64: Float64Tensor
    square_terms: Float64Tensor
    statistics: tuple[Float64Tensor, Float64Tensor]
    roots: tuple[Float64Tensor, Float64Tensor, Float64Tensor]
    width: int
    tolerance_normalized: Float64Tensor | None = None


@dataclass(frozen=True, slots=True)
class _RmsBackwardValues:
    operands: tuple[Float64Tensor, Float64Tensor, Float64Tensor]
    scaled_gradient: Float64Tensor
    projection_terms: Float64Tensor
    projection: tuple[Float64Tensor, Float64Tensor]
    width: int


def _rms_input_amplification(
    residual: Float64Tensor,
    scale: Float64Tensor,
    inverse_root_mean_square: Float64Tensor,
) -> float:
    width = residual.shape[1]
    largest = 0.0
    for row, inverse in zip(residual, inverse_root_mean_square, strict=True):
        jacobian = np.diag(scale) @ (
            np.eye(width, dtype=np.float64) * inverse - np.outer(row, row) * (inverse**3 / width)
        )
        largest = max(largest, float(np.linalg.norm(jacobian, ord=2)))
    return largest


def _rms_forward_values(
    residual_stream: FloatTensor,
    scale: FloatTensor,
    epsilon: float,
    context: NumericContext,
) -> _RmsForwardValues:
    compute_residual = _compute_operand(residual_stream, context)
    compute_scale = _compute_operand(scale, context)
    residual_f64 = compute_residual.astype(np.float64)
    if context.tolerance_profile is not None and context.tolerance_profile != "T":
        values = tolerance_rms_forward(
            residual_f64, compute_scale.astype(np.float64), epsilon, context.tolerance_profile
        )
        return _RmsForwardValues(
            (compute_residual, compute_scale),
            residual_f64,
            values.squares,
            (values.square_sum, values.mean_square),
            (values.root_argument, values.root, values.inverse),
            residual_stream.shape[1],
            values.normalized,
        )
    square_terms = residual_f64 * residual_f64
    width = residual_stream.shape[1]
    square_sum = cast(Float64Tensor, np.sum(square_terms, axis=1, dtype=np.float64))
    mean_square = cast(Float64Tensor, square_sum / width)
    root_argument = mean_square + epsilon
    root_mean_square = np.sqrt(root_argument)
    inverse_root_mean_square = 1.0 / root_mean_square
    return _RmsForwardValues(
        (compute_residual, compute_scale),
        residual_f64,
        square_terms,
        (square_sum, mean_square),
        (root_argument, root_mean_square, inverse_root_mean_square),
        width,
    )


def _record_rms_forward_routes(
    recorder: NumericTraceRecorder,
    site: str,
    values: _RmsForwardValues,
) -> None:
    recorder.record_reduction(
        f"{site}.mean_square",
        "rms_mean_square",
        values.statistics[1],
        np.sum(np.abs(values.square_terms), axis=1, dtype=np.float64) / values.width,
        values.width,
    )
    _record_elementary(
        recorder,
        f"{site}.mean_square.divide",
        "division",
        (
            values.statistics[0],
            cast(Float64Tensor, np.asarray(float(values.width), dtype=np.float64)),
        ),
        values.statistics[1],
    )
    _record_elementary(
        recorder,
        f"{site}.inverse_root_mean_square.sqrt",
        "sqrt",
        (values.roots[0],),
        values.roots[1],
    )
    _record_elementary(
        recorder,
        f"{site}.inverse_root_mean_square.reciprocal",
        "reciprocal",
        (values.roots[1],),
        values.roots[2],
    )


def _record_rms_forward_dependencies(
    recorder: NumericTraceRecorder,
    site: str,
    source_site: str | None,
    values: _RmsForwardValues,
) -> None:
    scaled = values.residual_f64 * values.compute_operands[1].astype(np.float64)[None, :]
    row_norms = np.linalg.norm(scaled, axis=1)
    dependencies = (
        (
            f"{site}.mean_square.divide",
            float(np.max(0.5 * row_norms * values.roots[2] ** 3)),
        ),
        (
            f"{site}.inverse_root_mean_square.sqrt",
            float(np.max(row_norms / (values.roots[1] * values.roots[1]))),
        ),
        (f"{site}.inverse_root_mean_square.reciprocal", float(np.max(row_norms))),
    )
    for route, factor in dependencies:
        recorder.record_analytic_dependency(route, site, factor, "elementary_route_propagation")
        if route == f"{site}.mean_square.divide":
            recorder.record_analytic_dependency(
                f"{site}.mean_square",
                site,
                factor,
                "intrinsic_reduction_propagation",
            )
    if source_site is not None:
        recorder.record_analytic_dependency(
            source_site,
            site,
            _rms_input_amplification(
                values.residual_f64,
                values.compute_operands[1].astype(np.float64),
                values.roots[2],
            ),
            "rms_norm_jacobian_dependency",
        )


def rms_norm(
    residual_stream: FloatTensor,
    scale: FloatTensor,
    epsilon: float,
    *,
    context: NumericContext,
    route: RmsTraceRoute,
) -> tuple[FloatTensor, RmsCache | None]:
    """Evaluate RMSNorm and optionally retain its reverse-only operands."""
    values = _rms_forward_values(residual_stream, scale, epsilon, context)
    if context.recorder is not None:
        _record_rms_forward_routes(context.recorder, route.site, values)
        _record_rms_forward_dependencies(context.recorder, route.site, route.source_site, values)
    normalized_pre_round = values.tolerance_normalized
    if normalized_pre_round is None:
        normalized_pre_round = (
            values.residual_f64
            * values.roots[2][:, None]
            * values.compute_operands[1].astype(np.float64)[None, :]
        )
    normalized = store_activation(
        normalized_pre_round, context.numeric_mode, context.recorder, route.site
    )
    if not route.retain_cache:
        return normalized, None
    return normalized, RmsCache(
        immutable_float_tensor(values.compute_operands[0]),
        immutable_float_tensor(values.compute_operands[1]),
        immutable_float64_tensor(values.roots[2]),
    )


def _rms_backward_values(
    normalized_gradient: FloatTensor, cache: RmsCache, context: NumericContext
) -> _RmsBackwardValues:
    residual = _compute_operand(cache.residual_stream, context).astype(np.float64)
    gradient = _compute_operand(normalized_gradient, context).astype(np.float64)
    scale = _compute_operand(cache.scale, context).astype(np.float64)
    width = residual.shape[1]
    scaled_gradient = gradient * scale[None, :]
    projection_terms = scaled_gradient * residual
    projection_sum = cast(Float64Tensor, np.sum(projection_terms, axis=1, dtype=np.float64))
    projection = cast(Float64Tensor, projection_sum / width)
    return _RmsBackwardValues(
        (residual, gradient, scale),
        scaled_gradient,
        projection_terms,
        (projection_sum, projection),
        width,
    )


def _record_rms_backward_projection(
    recorder: NumericTraceRecorder,
    cache: RmsCache,
    site: str,
    source_site: str | None,
    values: _RmsBackwardValues,
) -> None:
    recorder.record_reduction(
        f"{site}.projection",
        "rms_backward_projection",
        values.projection[1],
        np.sum(np.abs(values.projection_terms), axis=1, dtype=np.float64) / values.width,
        values.width,
    )
    route = f"{site}.projection.divide"
    _record_elementary(
        recorder,
        route,
        "division",
        (
            values.projection[0],
            cast(Float64Tensor, np.asarray(float(values.width), dtype=np.float64)),
        ),
        values.projection[1],
    )
    factor = float(
        np.max(
            np.linalg.norm(
                values.operands[0] * (cache.inverse_root_mean_square**3)[:, None], axis=1
            )
        )
    )
    recorder.record_analytic_dependency(
        route, f"{site}.input_gradient", factor, "elementary_route_propagation"
    )
    recorder.record_analytic_dependency(
        f"{site}.projection",
        f"{site}.input_gradient",
        factor,
        "intrinsic_reduction_propagation",
    )
    if source_site is not None:
        recorder.record_analytic_dependency(
            source_site,
            f"{site}.input_gradient",
            _rms_input_amplification(
                values.operands[0], values.operands[2], cache.inverse_root_mean_square
            ),
            "rms_norm_jacobian_dependency",
        )
        scale_factor = float(
            np.max(
                np.linalg.norm(values.operands[0] * cache.inverse_root_mean_square[:, None], axis=0)
            )
        )
        recorder.record_analytic_dependency(
            source_site,
            f"{site}.scale_gradient",
            scale_factor,
            "rms_scale_gradient_dependency",
        )


def rms_norm_backward(
    normalized_gradient: FloatTensor,
    cache: RmsCache,
    context: NumericContext,
    site: str,
    *,
    normalized_gradient_source_site: str | None = None,
) -> tuple[FloatTensor, FloatTensor]:
    """Return a compute-mode RMS input gradient and an fp32 scale gradient."""

    if context.tolerance_profile is not None and context.tolerance_profile != "T":
        input_pre_round, scale_pre_round = tolerance_rms_backward(
            _compute_operand(cache.residual_stream, context).astype(np.float64),
            _compute_operand(cache.scale, context).astype(np.float64),
            _compute_operand(normalized_gradient, context).astype(np.float64),
            cache.inverse_root_mean_square,
            context.tolerance_profile,
        )
        return (
            store_activation(
                input_pre_round, context.numeric_mode, context.recorder, f"{site}.input_gradient"
            ),
            store_activation(scale_pre_round, "fp32", context.recorder, f"{site}.scale_gradient"),
        )

    values = _rms_backward_values(normalized_gradient, cache, context)
    if context.recorder is not None:
        _record_rms_backward_projection(
            context.recorder,
            cache,
            site,
            normalized_gradient_source_site,
            values,
        )
    input_pre_round = (
        values.scaled_gradient * cache.inverse_root_mean_square[:, None]
        - values.operands[0]
        * (cache.inverse_root_mean_square**3)[:, None]
        * values.projection[1][:, None]
    )
    scale_terms = values.operands[1] * values.operands[0] * cache.inverse_root_mean_square[:, None]
    scale_pre_round = cast(Float64Tensor, np.sum(scale_terms, axis=0, dtype=np.float64))
    if context.recorder is not None:
        context.recorder.record_reduction(
            f"{site}.scale_gradient",
            "rms_scale_gradient",
            scale_pre_round,
            cast(Float64Tensor, np.sum(np.abs(scale_terms), axis=0, dtype=np.float64)),
            values.operands[1].shape[0],
        )
    return (
        store_activation(
            input_pre_round,
            context.numeric_mode,
            context.recorder,
            f"{site}.input_gradient",
        ),
        store_activation(scale_pre_round, "fp32", context.recorder, f"{site}.scale_gradient"),
    )
