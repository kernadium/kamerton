"""Typed allocation, cache, and launch boundary for project-owned Triton RMSNorm."""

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
from ..errors import KernelError, KernelErrorCode
from . import _rms_norm_support as support
from ._rms_norm_cache import (
    RmsNormForwardCache,
    claim_matching_cache,
    create_cache,
    require_cache_route,
    require_matching_cache,
)


@dataclass(frozen=True, slots=True)
class RmsNormForwardResult(launch.DirectExecutionResult):
    """One normalized activation and the exact matching retained statistics."""

    normalized: TensorView
    cache: RmsNormForwardCache
    residual_stream_view_class: TensorViewClass
    normalization_scale_view_class: TensorViewClass

    @property
    def mean_square(self) -> TensorView:
        return self.cache.mean_square

    @property
    def inverse_root_mean_square(self) -> TensorView:
        return self.cache.inverse_root_mean_square


@dataclass(frozen=True, slots=True)
class RmsNormBackwardResult(launch.DirectExecutionResult):
    """Two fresh RMSNorm gradients and exact direct-route layout observations."""

    input_gradient: TensorView
    normalization_scale_gradient: TensorView
    result_gradient_view_class: TensorViewClass


def rms_norm_forward(
    residual_stream: TensorView,
    normalization_scale: TensorView,
    epsilon: float,
    scope: KernelExecutionScope,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> RmsNormForwardResult:
    """Execute gain-only GRAPH-001 RMSNorm and retain its matching fp32 statistics."""

    launch.require_scope(scope)
    tensors = _evaluate_forward(
        residual_stream, normalization_scale, epsilon, _finite_phase, retain_statistics=True
    )
    normalized = torch_backend.admit_contiguous_tensor(tensors.normalized)
    mean_square = torch_backend.admit_contiguous_tensor(tensors.mean_square)
    inverse = torch_backend.admit_contiguous_tensor(tensors.inverse_root_mean_square)
    outputs = (normalized, mean_square, inverse)
    support.require_fresh_outputs((residual_stream, normalization_scale), outputs)
    cache = create_cache(
        scope,
        residual_stream,
        normalization_scale,
        mean_square,
        inverse,
    )
    return RmsNormForwardResult(
        normalized,
        cache,
        residual_stream.view_class,
        normalization_scale.view_class,
    )


def rms_norm_value(
    residual_stream: TensorView,
    normalization_scale: TensorView,
    epsilon: float,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> TensorView:
    """Normalize without allocating statistics tensors or any backward cache."""

    tensors = _evaluate_forward(
        residual_stream, normalization_scale, epsilon, _finite_phase, retain_statistics=False
    )
    normalized = torch_backend.admit_contiguous_tensor(tensors.normalized)
    support.require_fresh_outputs((residual_stream, normalization_scale), (normalized,))
    return normalized


def _evaluate_forward(
    residual_stream: TensorView,
    normalization_scale: TensorView,
    epsilon: float,
    finite_phase: NonfinitePhase | None,
    *,
    retain_statistics: bool,
) -> support.ForwardTensors:
    launch.require_rank(residual_stream, 2, "residual_stream")
    launch.require_rank(normalization_scale, 1, "normalization_scale")
    batch_size, model_width = residual_stream.descriptor.shape_dimensions
    if normalization_scale.descriptor.shape_dimensions != (model_width,):
        raise KernelError(
            KernelErrorCode.DIMENSION_MISMATCH,
            "RMSNorm scale width differs from the residual-stream width",
        )
    compute_epsilon = support.require_compute_epsilon(epsilon)
    support.require_compute_route((residual_stream, normalization_scale))
    support.require_extent((batch_size, model_width))
    support.require_extent((batch_size,))
    kernel_module = support.load_kernel_module()
    tensors = support.allocate_forward_tensors(
        residual_stream,
        (batch_size, model_width),
        compute_epsilon,
        finite_phase,
        retain_statistics=retain_statistics,
    )
    _launch_forward(
        kernel_module,
        residual_stream,
        normalization_scale,
        tensors,
        finite_phase,
    )
    return tensors


def rms_norm_backward(
    cache: RmsNormForwardCache,
    result_gradient: TensorView,
    scope: KernelExecutionScope,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> RmsNormBackwardResult:
    """Consume one matching forward cache and execute both GRAPH-001 RMSNorm gradients."""

    launch.require_scope(scope)
    forward_cache = require_matching_cache(cache, scope)
    launch.require_rank(result_gradient, 2, "result_gradient")
    residual_stream = forward_cache.residual_stream
    normalization_scale = forward_cache.normalization_scale
    batch_size, model_width = residual_stream.descriptor.shape_dimensions
    if result_gradient.descriptor.shape_dimensions != (batch_size, model_width):
        raise KernelError(
            KernelErrorCode.DIMENSION_MISMATCH,
            "RMSNorm result-gradient dimensions differ from the matching forward cache",
        )
    support.require_compute_route((residual_stream, normalization_scale, result_gradient))
    require_cache_route(forward_cache)
    support.require_extent((batch_size, model_width))
    support.require_extent((model_width,))
    claim_matching_cache(forward_cache, scope)
    kernel_module = support.load_kernel_module()
    tensors = support.allocate_backward_tensors(
        residual_stream,
        batch_size,
        model_width,
        _finite_phase,
    )
    _launch_backward(
        kernel_module,
        forward_cache,
        result_gradient,
        tensors,
        _finite_phase,
    )
    input_gradient = torch_backend.admit_contiguous_tensor(tensors.input_gradient)
    scale_gradient = torch_backend.admit_contiguous_tensor(tensors.scale_gradient)
    outputs = (input_gradient, scale_gradient)
    inputs = (
        residual_stream,
        normalization_scale,
        result_gradient,
        forward_cache.mean_square,
        forward_cache.inverse_root_mean_square,
    )
    support.require_fresh_outputs(inputs, outputs)
    return RmsNormBackwardResult(*outputs, result_gradient.view_class)


def _launch_forward(
    kernel_module: support.RmsNormKernelModule,
    residual_stream: TensorView,
    normalization_scale: TensorView,
    tensors: support.ForwardTensors,
    finite_phase: NonfinitePhase | None,
) -> None:
    residual_descriptor = residual_stream.descriptor
    scale_descriptor = normalization_scale.descriptor
    batch_size, model_width = residual_descriptor.shape_dimensions
    block_width = support.block_width_for_row(model_width)
    with finite_checked_launch(
        kernel_module, tensors.nonfinite_flag, finite_phase, "rms_norm_forward"
    ):
        kernel_module._rms_norm_forward_kernel[(batch_size,)](
            torch_backend._kernel_storage_tensor(residual_stream),
            torch_backend._kernel_storage_tensor(normalization_scale),
            tensors.epsilon,
            tensors.normalized,
            tensors.mean_square,
            tensors.inverse_root_mean_square,
            tensors.nonfinite_flag,
            model_width,
            residual_descriptor.element_dtype is ElementDataType.BF16,
            residual_descriptor.storage_offset_elements,
            residual_descriptor.strides_elements[0],
            residual_descriptor.strides_elements[1],
            scale_descriptor.storage_offset_elements,
            scale_descriptor.strides_elements[0],
            block_width=block_width,
            retain_statistics=tensors.mean_square is not None,
            single_pass=model_width <= block_width,
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )


def _launch_backward(
    kernel_module: support.RmsNormKernelModule,
    cache: RmsNormForwardCache,
    result_gradient: TensorView,
    tensors: support.BackwardTensors,
    finite_phase: NonfinitePhase | None,
) -> None:
    residual = cache.residual_stream
    residual_descriptor = residual.descriptor
    scale_descriptor = cache.normalization_scale.descriptor
    gradient_descriptor = result_gradient.descriptor
    inverse_descriptor = cache.inverse_root_mean_square.descriptor
    batch_size, model_width = residual_descriptor.shape_dimensions
    common_arguments = (
        torch_backend._kernel_storage_tensor(residual),
        torch_backend._kernel_storage_tensor(cache.normalization_scale),
        torch_backend._kernel_storage_tensor(result_gradient),
        torch_backend._kernel_storage_tensor(cache.inverse_root_mean_square),
    )
    descriptor_arguments = (
        residual_descriptor.storage_offset_elements,
        residual_descriptor.strides_elements[0],
        residual_descriptor.strides_elements[1],
        scale_descriptor.storage_offset_elements,
        scale_descriptor.strides_elements[0],
        gradient_descriptor.storage_offset_elements,
        gradient_descriptor.strides_elements[0],
        gradient_descriptor.strides_elements[1],
        inverse_descriptor.storage_offset_elements,
        inverse_descriptor.strides_elements[0],
    )
    block_width = support.block_width_for_row(model_width)
    with finite_checked_launch(
        kernel_module, tensors.nonfinite_flag, finite_phase, "rms_norm_backward"
    ):
        kernel_module._rms_norm_input_gradient_kernel[(batch_size,)](
            *common_arguments,
            tensors.input_gradient,
            tensors.nonfinite_flag,
            model_width,
            residual_descriptor.element_dtype is ElementDataType.BF16,
            *descriptor_arguments,
            block_width=block_width,
            single_pass=model_width <= block_width,
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )
        _launch_scale_gradient(
            kernel_module,
            common_arguments,
            descriptor_arguments,
            tensors,
            (batch_size, model_width),
        )


def _launch_scale_gradient(
    kernel_module: support.RmsNormKernelModule,
    common_arguments: tuple[object, ...],
    descriptor_arguments: tuple[int, ...],
    tensors: support.BackwardTensors,
    shape: tuple[int, int],
) -> None:
    batch_size, model_width = shape
    residual, _scale, gradient, inverse = common_arguments
    residual_offset, residual_row, residual_column = descriptor_arguments[:3]
    gradient_offset, gradient_row, gradient_column = descriptor_arguments[5:8]
    inverse_offset, inverse_stride = descriptor_arguments[8:]
    block_columns, block_rows = support.scale_gradient_tile(batch_size, model_width)
    column_tiles = support.ceil_div(model_width, block_columns)
    split_count = support.scale_gradient_split_count(batch_size)
    if split_count > 1 and tensors.scale_gradient_partials is not None:
        kernel_module._rms_norm_scale_gradient_partial_kernel[(column_tiles, split_count)](
            residual,
            gradient,
            inverse,
            tensors.scale_gradient_partials,
            tensors.nonfinite_flag,
            batch_size,
            model_width,
            residual_offset,
            residual_row,
            residual_column,
            gradient_offset,
            gradient_row,
            gradient_column,
            inverse_offset,
            inverse_stride,
            split_count=split_count,
            block_columns=block_columns,
            block_rows=block_rows,
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )
        kernel_module._rms_norm_scale_gradient_finalize_kernel[(column_tiles,)](
            tensors.scale_gradient_partials,
            tensors.scale_gradient,
            tensors.nonfinite_flag,
            model_width,
            split_count=split_count,
            block_columns=block_columns,
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )
        return
    kernel_module._rms_norm_scale_gradient_kernel[(column_tiles,)](
        residual,
        gradient,
        inverse,
        tensors.scale_gradient,
        tensors.nonfinite_flag,
        batch_size,
        model_width,
        residual_offset,
        residual_row,
        residual_column,
        gradient_offset,
        gradient_row,
        gradient_column,
        inverse_offset,
        inverse_stride,
        block_columns=block_columns,
        block_rows=block_rows,
        enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
    )
