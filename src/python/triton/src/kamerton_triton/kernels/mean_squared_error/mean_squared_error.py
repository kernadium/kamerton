"""Typed allocation, cache, and launch boundary for Triton mean-squared error."""

from __future__ import annotations

from dataclasses import dataclass

from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.compile_policy import STRICT_ENABLE_FP_FUSION
from kamerton_triton.data_type import ElementDataType, TensorView, TensorViewClass

from .. import _launch_support as launch
from .._nonfinite import (
    NonfinitePhase,
    finite_checked_launch,
)
from ..cache import KernelExecutionScope
from . import _mean_squared_error_support as support
from ._mean_squared_error_cache import (
    MeanSquaredErrorForwardCache,
    claim_mean_squared_error_cache,
    create_mean_squared_error_cache,
    require_cache_route,
    require_mean_squared_error_cache,
)


@dataclass(frozen=True, slots=True)
class MeanSquaredErrorForwardResult(launch.DirectExecutionResult):
    """One fresh fp32 scalar loss and its exact retained operand cache."""

    loss: TensorView
    cache: MeanSquaredErrorForwardCache
    prediction_view_class: TensorViewClass
    target_view_class: TensorViewClass


@dataclass(frozen=True, slots=True)
class MeanSquaredErrorBackwardResult(launch.DirectExecutionResult):
    """One fresh prediction gradient and the direct scalar-gradient route."""

    prediction_gradient: TensorView
    loss_gradient_view_class: TensorViewClass


def mean_squared_error_forward(
    prediction: TensorView,
    target: TensorView,
    scope: KernelExecutionScope,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> MeanSquaredErrorForwardResult:
    """Reduce all stored prediction errors into one fresh fp32 scalar loss."""

    launch.require_scope(scope)
    loss = mean_squared_error_value(prediction, target, _finite_phase=_finite_phase)
    cache = create_mean_squared_error_cache(scope, prediction, target)
    return MeanSquaredErrorForwardResult(
        loss,
        cache,
        prediction.view_class,
        target.view_class,
    )


def mean_squared_error_value(
    prediction: TensorView,
    target: TensorView,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> TensorView:
    """Compute the scalar loss without retaining prediction or target for backward."""

    support.require_direct_pair(prediction, target)
    support.require_compute_pair(prediction, target)
    element_count = support.require_element_count(prediction)
    kernel_module = support.load_kernel_module()
    tensors = support.allocate_forward_tensors(
        prediction,
        target,
        element_count,
        _finite_phase,
    )
    _launch_forward(kernel_module, prediction, target, element_count, tensors)
    loss = torch_backend.admit_contiguous_tensor(tensors.loss)
    support.require_fresh_output((prediction, target), loss, "mean_squared_error_forward")
    return loss


def mean_squared_error_backward(
    cache: MeanSquaredErrorForwardCache,
    loss_gradient: TensorView,
    scope: KernelExecutionScope,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> MeanSquaredErrorBackwardResult:
    """Consume exact forward state and evaluate the fresh prediction gradient."""

    launch.require_scope(scope)
    forward_cache = require_mean_squared_error_cache(cache, scope)
    require_cache_route(forward_cache)
    prediction = forward_cache.prediction
    target = forward_cache.target
    support.require_pair_contract(prediction, target)
    support.require_compute_pair(prediction, target)
    support.require_loss_gradient(loss_gradient, prediction)
    element_count = support.require_element_count(prediction)
    claim_mean_squared_error_cache(forward_cache, scope)
    kernel_module = support.load_kernel_module()
    tensors = support.allocate_backward_tensors(prediction, target, _finite_phase)
    _launch_backward(
        kernel_module,
        forward_cache,
        loss_gradient,
        element_count,
        tensors,
    )
    prediction_gradient = torch_backend.admit_contiguous_tensor(tensors.prediction_gradient)
    support.require_fresh_output(
        (prediction, target, loss_gradient),
        prediction_gradient,
        "mean_squared_error_backward",
    )
    return MeanSquaredErrorBackwardResult(
        prediction_gradient,
        loss_gradient.view_class,
    )


def _launch_forward(
    kernel_module: support.MeanSquaredErrorKernelModule,
    prediction: TensorView,
    target: TensorView,
    element_count: int,
    tensors: support.ForwardTensors,
) -> None:
    prediction_descriptor = prediction.descriptor
    target_descriptor = target.descriptor
    partial_count = support.partial_count_for(element_count)
    finite_phase = tensors.finite_phase
    with finite_checked_launch(
        kernel_module, tensors.nonfinite_flag, finite_phase, "mean_squared_error_forward"
    ):
        kernel_module._mean_squared_error_partial_kernel[(partial_count,)](
            torch_backend._kernel_storage_tensor(prediction),
            torch_backend._kernel_storage_tensor(target),
            tensors.partial_sums,
            tensors.nonfinite_flag,
            tensors.prediction_layout,
            tensors.target_layout,
            element_count,
            prediction_descriptor.storage_offset_elements,
            target_descriptor.storage_offset_elements,
            prediction_descriptor.rank,
            reduction_block_size=support.REDUCTION_BLOCK_SIZE,
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )
        kernel_module._mean_squared_error_finalize_kernel[(1,)](
            tensors.partial_sums,
            tensors.loss,
            tensors.nonfinite_flag,
            partial_count,
            element_count,
            reduction_block_size=support.REDUCTION_BLOCK_SIZE,
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )


def _launch_backward(
    kernel_module: support.MeanSquaredErrorKernelModule,
    cache: MeanSquaredErrorForwardCache,
    loss_gradient: TensorView,
    element_count: int,
    tensors: support.BackwardTensors,
) -> None:
    prediction_descriptor = cache.prediction.descriptor
    target_descriptor = cache.target.descriptor
    loss_gradient_descriptor = loss_gradient.descriptor
    finite_phase = tensors.finite_phase
    with finite_checked_launch(
        kernel_module, tensors.nonfinite_flag, finite_phase, "mean_squared_error_backward"
    ):
        kernel_module._mean_squared_error_backward_kernel[launch.launch_grid(element_count)](
            torch_backend._kernel_storage_tensor(cache.prediction),
            torch_backend._kernel_storage_tensor(cache.target),
            torch_backend._kernel_storage_tensor(loss_gradient),
            tensors.prediction_gradient,
            tensors.nonfinite_flag,
            tensors.prediction_layout,
            tensors.target_layout,
            element_count,
            prediction_descriptor.element_dtype is ElementDataType.BF16,
            prediction_descriptor.storage_offset_elements,
            target_descriptor.storage_offset_elements,
            loss_gradient_descriptor.storage_offset_elements,
            prediction_descriptor.rank,
            block_size=launch.POINTWISE_BLOCK_SIZE,
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )
