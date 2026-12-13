"""Fused GRAPH-001 loss routes with immutable numerical observations."""

from dataclasses import dataclass
from typing import assert_never

import numpy as np

from ..configuration import ModelConfiguration, WorkloadConfiguration
from ..data_type import (
    Float64Tensor,
    FloatTensor,
    NumericMode,
    Target,
    require_finite,
    require_tensor,
)
from ..errors import CanonicalReferenceError
from .numeric_trace import ElementaryFunctionFamily, ElementaryFunctionTrace, NumericTraceRecorder
from .operators import NumericContext, store_activation


@dataclass(frozen=True, slots=True)
class _SoftmaxValues:
    output: Float64Tensor
    row_maximum: Float64Tensor
    log_denominator: Float64Tensor
    probability: Float64Tensor | None


@dataclass(frozen=True, slots=True)
class _MeanSquaredErrorValues:
    loss: np.float32
    error: Float64Tensor
    denominator_argument: Float64Tensor


@dataclass(frozen=True, slots=True)
class _SoftmaxCrossEntropyValues:
    loss: np.float32
    probability: Float64Tensor | None
    batch_argument: Float64Tensor


@dataclass(frozen=True, slots=True)
class _LossEvaluationContext:
    numeric_mode: NumericMode
    recorder: NumericTraceRecorder | None
    retain_probability: bool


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


def _mean_squared_error_values(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    output: FloatTensor,
    target: Target,
    context: _LossEvaluationContext,
) -> _MeanSquaredErrorValues:
    recorder = context.recorder
    checked_target = require_tensor(
        target,
        np.float32,
        (workload_configuration.batch_size, configuration.output_width),
        "mean_squared_error target",
    )
    require_finite(checked_target, "target")
    compute_target = store_activation(
        checked_target.astype(np.float64), context.numeric_mode, recorder, "target"
    )
    error = output.astype(np.float64) - compute_target.astype(np.float64)
    denominator = workload_configuration.batch_size * configuration.output_width
    square_terms = error * error
    loss_sum = np.asarray(np.sum(square_terms, dtype=np.float64), dtype=np.float64)
    loss_pre_round = np.asarray(loss_sum / denominator, dtype=np.float64)
    denominator_argument = np.asarray(float(denominator), dtype=np.float64)
    if recorder is not None:
        recorder.record_reduction(
            "loss",
            "mse_loss",
            loss_pre_round,
            np.asarray(
                np.sum(np.abs(square_terms), dtype=np.float64) / denominator,
                dtype=np.float64,
            ),
            denominator,
        )
        _record_elementary(
            recorder,
            "loss.mse.mean.divide",
            "division",
            (loss_sum, denominator_argument),
            loss_pre_round,
        )
        recorder.record_analytic_dependency(
            "loss.mse.mean.divide", "loss", 1.0, "elementary_route_propagation"
        )
    stored_loss = store_activation(loss_pre_round, "fp32", recorder, "loss")
    return _MeanSquaredErrorValues(np.float32(stored_loss.item()), error, denominator_argument)


def _mean_squared_error_loss(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    output: FloatTensor,
    target: Target,
    context: _LossEvaluationContext,
) -> tuple[np.float32, FloatTensor]:
    values = _mean_squared_error_values(
        configuration, workload_configuration, output, target, context
    )
    recorder = context.recorder
    gradient_numerator = np.asarray(2.0 * values.error, dtype=np.float64)
    gradient_pre_round = np.asarray(
        gradient_numerator / (workload_configuration.batch_size * configuration.output_width),
        dtype=np.float64,
    )
    if recorder is not None:
        _record_elementary(
            recorder,
            "output_gradient.mse.divide",
            "division",
            (gradient_numerator, values.denominator_argument),
            gradient_pre_round,
        )
        recorder.record_analytic_dependency(
            "output_gradient.mse.divide",
            "output_gradient",
            1.0,
            "elementary_route_propagation",
        )
    output_gradient = store_activation(
        gradient_pre_round, context.numeric_mode, recorder, "output_gradient"
    )
    return values.loss, output_gradient


def _record_softmax_route_dependencies(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    recorder: NumericTraceRecorder,
    exponential: Float64Tensor,
    denominator: Float64Tensor,
) -> None:
    batch_size = workload_configuration.batch_size
    output_width = configuration.output_width
    loss_coefficients = np.broadcast_to(
        (1.0 / (batch_size * denominator))[:, None], exponential.shape
    )
    recorder.record_analytic_dependency(
        "softmax_probability.exp",
        "loss",
        float(np.linalg.norm(loss_coefficients.reshape(-1), ord=2)),
        "elementary_route_propagation",
    )
    probability_factor = 0.0
    denominator_probability_factor = 0.0
    for row_exponential, row_denominator in zip(exponential, denominator, strict=True):
        jacobian = np.eye(output_width, dtype=np.float64) / row_denominator - np.outer(
            row_exponential, np.ones(output_width, dtype=np.float64)
        ) / (row_denominator * row_denominator)
        probability_factor = max(
            probability_factor,
            float(np.linalg.norm(jacobian, ord=2)) / batch_size,
        )
        denominator_probability_factor = max(
            denominator_probability_factor,
            float(np.linalg.norm(row_exponential, ord=2))
            / (batch_size * row_denominator * row_denominator),
        )
    for route, target, factor in (
        ("softmax_probability.exp", "output_gradient", probability_factor),
        ("loss.logsumexp.log", "loss", 1.0 / float(np.sqrt(batch_size))),
        (
            "softmax_probability.normalize.divide",
            "output_gradient",
            1.0 / batch_size,
        ),
    ):
        recorder.record_analytic_dependency(route, target, factor, "elementary_route_propagation")
    recorder.record_analytic_dependency(
        "softmax_denominator",
        "loss",
        float(np.linalg.norm(1.0 / (batch_size * denominator), ord=2)),
        "intrinsic_reduction_propagation",
    )
    recorder.record_analytic_dependency(
        "softmax_denominator",
        "output_gradient",
        denominator_probability_factor,
        "intrinsic_reduction_propagation",
    )


def _softmax_values(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    output: FloatTensor,
    context: _LossEvaluationContext,
) -> _SoftmaxValues:
    recorder = context.recorder
    output_f64 = output.astype(np.float64)
    row_maximum = np.max(output_f64, axis=1, keepdims=True)
    exponential_argument = np.asarray(output_f64 - row_maximum, dtype=np.float64)
    exponential = np.asarray(np.exp(exponential_argument), dtype=np.float64)
    denominator = np.asarray(np.sum(exponential, axis=1, dtype=np.float64), dtype=np.float64)
    if recorder is not None:
        recorder.record_reduction(
            "softmax_denominator",
            "softmax_denominator",
            denominator,
            np.asarray(np.sum(np.abs(exponential), axis=1, dtype=np.float64), dtype=np.float64),
            configuration.output_width,
        )
        _record_elementary(
            recorder, "softmax_probability.exp", "exp", (exponential_argument,), exponential
        )
    log_denominator = np.asarray(np.log(denominator), dtype=np.float64)
    probability: Float64Tensor | None = None
    if context.retain_probability:
        probability_denominator = np.asarray(denominator[:, None], dtype=np.float64)
        probability = np.asarray(exponential / probability_denominator, dtype=np.float64)
    if recorder is not None and probability is not None:
        _record_elementary(recorder, "loss.logsumexp.log", "log", (denominator,), log_denominator)
        _record_elementary(
            recorder,
            "softmax_probability.normalize.divide",
            "division",
            (exponential, probability_denominator),
            probability,
        )
        _record_softmax_route_dependencies(
            configuration, workload_configuration, recorder, exponential, denominator
        )
    return _SoftmaxValues(output_f64, row_maximum, log_denominator, probability)


def _cross_entropy_mean(
    workload_configuration: WorkloadConfiguration,
    loss_rows: Float64Tensor,
    recorder: NumericTraceRecorder | None,
) -> tuple[Float64Tensor, Float64Tensor]:
    loss_sum = np.asarray(np.sum(loss_rows, dtype=np.float64), dtype=np.float64)
    loss_pre_round = np.asarray(loss_sum / workload_configuration.batch_size, dtype=np.float64)
    batch_argument = np.asarray(float(workload_configuration.batch_size), dtype=np.float64)
    if recorder is not None:
        recorder.record_reduction(
            "loss",
            "cross_entropy_loss",
            loss_pre_round,
            np.asarray(
                np.sum(np.abs(loss_rows), dtype=np.float64) / workload_configuration.batch_size,
                dtype=np.float64,
            ),
            workload_configuration.batch_size,
        )
        _record_elementary(
            recorder,
            "loss.cross_entropy.mean.divide",
            "division",
            (loss_sum, batch_argument),
            loss_pre_round,
        )
        recorder.record_analytic_dependency(
            "loss.cross_entropy.mean.divide",
            "loss",
            1.0,
            "elementary_route_propagation",
        )
    return loss_pre_round, batch_argument


def _cross_entropy_gradient(
    workload_configuration: WorkloadConfiguration,
    probability: Float64Tensor,
    batch_argument: Float64Tensor,
    context: _LossEvaluationContext,
) -> FloatTensor:
    recorder = context.recorder
    gradient_pre_round = np.asarray(
        probability / workload_configuration.batch_size, dtype=np.float64
    )
    if recorder is not None:
        _record_elementary(
            recorder,
            "output_gradient.cross_entropy.divide",
            "division",
            (probability, batch_argument),
            gradient_pre_round,
        )
        recorder.record_analytic_dependency(
            "output_gradient.cross_entropy.divide",
            "output_gradient",
            1.0,
            "elementary_route_propagation",
        )
    return store_activation(gradient_pre_round, context.numeric_mode, recorder, "output_gradient")


def _softmax_cross_entropy_values(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    output: FloatTensor,
    target: Target,
    context: _LossEvaluationContext,
) -> _SoftmaxCrossEntropyValues:
    recorder = context.recorder
    class_index = require_tensor(
        target,
        np.uint32,
        (workload_configuration.batch_size,),
        "softmax_cross_entropy target",
    )
    if bool(np.any(class_index >= configuration.output_width)):
        raise CanonicalReferenceError("softmax_cross_entropy class_index is out of range")
    values = _softmax_values(
        configuration,
        workload_configuration,
        output,
        context,
    )
    rows = np.arange(workload_configuration.batch_size)
    indices = class_index.astype(np.int64)
    selected = values.output[rows, indices]
    loss_rows = np.asarray(
        values.log_denominator + (values.row_maximum[:, 0] - selected),
        dtype=np.float64,
    )
    loss_pre_round, batch_argument = _cross_entropy_mean(
        workload_configuration, loss_rows, recorder
    )
    stored_loss = store_activation(loss_pre_round, "fp32", recorder, "loss")
    if values.probability is not None:
        values.probability[rows, indices] -= 1.0
    return _SoftmaxCrossEntropyValues(
        np.float32(stored_loss.item()),
        values.probability,
        batch_argument,
    )


def _softmax_cross_entropy_loss(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    output: FloatTensor,
    target: Target,
    context: _LossEvaluationContext,
) -> tuple[np.float32, FloatTensor]:
    values = _softmax_cross_entropy_values(
        configuration,
        workload_configuration,
        output,
        target,
        context,
    )
    if values.probability is None:
        raise AssertionError("loss-gradient evaluation omitted softmax probability")
    output_gradient = _cross_entropy_gradient(
        workload_configuration,
        values.probability,
        values.batch_argument,
        context,
    )
    return values.loss, output_gradient


def loss_value(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    output: FloatTensor,
    target: Target,
    numeric_mode: NumericMode,
) -> np.float32:
    """Evaluate only the configured stored loss without constructing an output gradient."""

    match workload_configuration.loss_identity:
        case "mean_squared_error":
            return _mean_squared_error_values(
                configuration,
                workload_configuration,
                output,
                target,
                _LossEvaluationContext(numeric_mode, None, False),
            ).loss
        case "softmax_cross_entropy":
            return _softmax_cross_entropy_values(
                configuration,
                workload_configuration,
                output,
                target,
                _LossEvaluationContext(numeric_mode, None, False),
            ).loss
        case None:
            raise CanonicalReferenceError("loss evaluation requires a nonnull loss_identity")
        case unreachable:
            assert_never(unreachable)


def loss_gradient(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    output: FloatTensor,
    target: Target,
    context: NumericContext,
) -> tuple[np.float32, FloatTensor]:
    """Evaluate the configured fused loss and its stored output gradient."""

    match workload_configuration.loss_identity:
        case "mean_squared_error":
            return _mean_squared_error_loss(
                configuration,
                workload_configuration,
                output,
                target,
                _LossEvaluationContext(context.numeric_mode, context.recorder, True),
            )
        case "softmax_cross_entropy":
            return _softmax_cross_entropy_loss(
                configuration,
                workload_configuration,
                output,
                target,
                _LossEvaluationContext(context.numeric_mode, context.recorder, True),
            )
        case None:
            raise CanonicalReferenceError("loss evaluation requires a nonnull loss_identity")
        case unreachable:
            assert_never(unreachable)
