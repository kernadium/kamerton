"""Typed allocation and launch boundary for project-owned Triton dense kernels."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Protocol, cast

from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.compile_policy import STRICT_ENABLE_FP_FUSION
from kamerton_triton._internal.tile_choices import TileChoiceEvidence
from kamerton_triton.data_type import ElementDataType, TensorView, TensorViewClass

from .._launch_support import (
    DeviceRefusals,
    DirectExecutionResult,
    LaunchableKernel,
    load_device_module,
    require_device_views,
    require_extent,
    require_fresh_outputs,
    require_rank,
)
from .._nonfinite import (
    NonfinitePhase,
    finite_checked_launch,
    record_matrix_launch,
    select_nonfinite_flag,
)
from ..errors import KernelError, KernelErrorCode
from ._strided_product import (
    StridedOperand,
    StridedProduct,
    StridedProductKernelModule,
    launch_strided_product,
)

_SUPPORTED_ELEMENT_DATA_TYPES = frozenset((ElementDataType.FP32, ElementDataType.BF16))
_DEVICE_REFUSALS = DeviceRefusals(
    mismatch="dense operands must share one device", device="CUDA/ROCm Torch device"
)


class _DenseKernelModule(StridedProductKernelModule, Protocol):
    _clear_flag_kernel: LaunchableKernel
    _dense_bias_gradient_kernel: LaunchableKernel


@dataclass(frozen=True, slots=True)
class _DenseBackwardTensors:
    input_gradient: object
    weight_gradient: object
    bias_gradient: object
    nonfinite_flag: object


@dataclass(frozen=True, slots=True)
class DenseForwardResult(DirectExecutionResult):
    """One affine result plus exact direct-route layout and tile observations."""

    result: TensorView
    input_view_class: TensorViewClass
    weight_view_class: TensorViewClass
    bias_view_class: TensorViewClass
    tile_choice: TileChoiceEvidence


@dataclass(frozen=True, slots=True)
class WeightGradientProductResult(DirectExecutionResult):
    """One fresh fp32 weight gradient plus exact direct-route layout and tile observations."""

    result: TensorView
    input_view_class: TensorViewClass
    result_gradient_view_class: TensorViewClass
    tile_choice: TileChoiceEvidence


@dataclass(frozen=True, slots=True)
class DenseBackwardResult(DirectExecutionResult):
    """Three fresh gradients plus exact direct-route layout and tile observations."""

    input_gradient: TensorView
    weight_gradient: TensorView
    bias_gradient: TensorView
    input_view_class: TensorViewClass
    weight_view_class: TensorViewClass
    result_gradient_view_class: TensorViewClass
    input_gradient_tile_choice: TileChoiceEvidence
    weight_gradient_tile_choice: TileChoiceEvidence


def dense_forward(
    input_view: TensorView,
    weight: TensorView,
    bias: TensorView,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> DenseForwardResult:
    """Execute GRAPH-001 affine projection; the bias joins the accumulator before one store."""

    require_rank(input_view, 2, "input")
    require_rank(weight, 2, "weight")
    require_rank(bias, 1, "bias")
    batch_size, input_width = input_view.descriptor.shape_dimensions
    output_width, weight_input_width = weight.descriptor.shape_dimensions
    if input_width != weight_input_width or bias.descriptor.shape_dimensions != (output_width,):
        raise KernelError(
            KernelErrorCode.DIMENSION_MISMATCH,
            "dense input, [output,input] weight, and output bias dimensions differ",
        )
    _require_common_route((input_view, weight, bias))
    result_shape = (batch_size, output_width)
    require_extent(result_shape, "dense")
    kernel_module = _load_kernel_module()
    result_tensor = _allocate(input_view, result_shape, input_view.descriptor.element_dtype)
    nonfinite_flag = select_nonfinite_flag(input_view, _finite_phase)
    input_strides = input_view.descriptor.strides_elements
    weight_strides = weight.descriptor.strides_elements
    with finite_checked_launch(kernel_module, nonfinite_flag, _finite_phase, "dense_forward"):
        # Y = X W^T + b: W [output, input] is read as [input, output] by swapping its strides.
        tile_choice = launch_strided_product(
            kernel_module,
            StridedProduct(
                StridedOperand(input_view, input_strides[0], input_strides[1]),
                StridedOperand(weight, weight_strides[0], weight_strides[1]),
                bias,
                result_tensor,
                input_view.descriptor.element_dtype,
                nonfinite_flag,
                (batch_size, output_width, input_width),
            ),
        )
        record_matrix_launch(_finite_phase)
    result = torch_backend.admit_contiguous_tensor(result_tensor)
    require_fresh_outputs((input_view, weight, bias), (result,), "dense")
    return DenseForwardResult(
        result,
        input_view.view_class,
        weight.view_class,
        bias.view_class,
        tile_choice,
    )


def dense_backward(
    input_view: TensorView,
    weight: TensorView,
    result_gradient: TensorView,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> DenseBackwardResult:
    """Execute the three GRAPH-001 affine-projection gradients."""

    require_rank(input_view, 2, "input")
    require_rank(weight, 2, "weight")
    require_rank(result_gradient, 2, "result_gradient")
    batch_size, input_width = input_view.descriptor.shape_dimensions
    output_width, weight_input_width = weight.descriptor.shape_dimensions
    if input_width != weight_input_width or result_gradient.descriptor.shape_dimensions != (
        batch_size,
        output_width,
    ):
        raise KernelError(
            KernelErrorCode.DIMENSION_MISMATCH,
            "dense input, weight, and result-gradient dimensions differ",
        )
    _require_common_route((input_view, weight, result_gradient))
    input_gradient_shape = (batch_size, input_width)
    weight_gradient_shape = (output_width, input_width)
    bias_gradient_shape = (output_width,)
    for output_shape in (input_gradient_shape, weight_gradient_shape, bias_gradient_shape):
        require_extent(output_shape, "dense")
    kernel_module = _load_kernel_module()
    input_gradient_tensor = _allocate(
        input_view,
        input_gradient_shape,
        input_view.descriptor.element_dtype,
    )
    weight_gradient_tensor = _allocate(input_view, weight_gradient_shape, ElementDataType.FP32)
    bias_gradient_tensor = _allocate(input_view, bias_gradient_shape, ElementDataType.FP32)
    nonfinite_flag = select_nonfinite_flag(input_view, _finite_phase)
    gradient_tile_choices = _launch_backward(
        kernel_module,
        (input_view, weight, result_gradient),
        _DenseBackwardTensors(
            input_gradient_tensor,
            weight_gradient_tensor,
            bias_gradient_tensor,
            nonfinite_flag,
        ),
        _finite_phase,
    )
    input_gradient = torch_backend.admit_contiguous_tensor(input_gradient_tensor)
    weight_gradient = torch_backend.admit_contiguous_tensor(weight_gradient_tensor)
    bias_gradient = torch_backend.admit_contiguous_tensor(bias_gradient_tensor)
    outputs = (input_gradient, weight_gradient, bias_gradient)
    require_fresh_outputs((input_view, weight, result_gradient), outputs, "dense")
    return DenseBackwardResult(
        *outputs,
        input_view.view_class,
        weight.view_class,
        result_gradient.view_class,
        *gradient_tile_choices,
    )


def _weight_gradient_product(
    input_view: TensorView,
    result_gradient: TensorView,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> WeightGradientProductResult:
    """Execute dW = dY^T X directly from compute-dtype operands into a fresh fp32 gradient."""

    require_rank(input_view, 2, "input")
    require_rank(result_gradient, 2, "result_gradient")
    batch_size, input_width = input_view.descriptor.shape_dimensions
    gradient_batch, output_width = result_gradient.descriptor.shape_dimensions
    if batch_size != gradient_batch:
        raise KernelError(
            KernelErrorCode.DIMENSION_MISMATCH,
            "weight-gradient input and result-gradient batch dimensions differ",
        )
    _require_common_route((input_view, result_gradient))
    weight_gradient_shape = (output_width, input_width)
    require_extent(weight_gradient_shape, "weight_gradient")
    kernel_module = _load_kernel_module()
    weight_gradient_tensor = _allocate(input_view, weight_gradient_shape, ElementDataType.FP32)
    nonfinite_flag = select_nonfinite_flag(input_view, _finite_phase)
    with finite_checked_launch(
        kernel_module, nonfinite_flag, _finite_phase, "weight_gradient_product"
    ):
        tile_choice = _launch_weight_gradient(
            kernel_module,
            input_view,
            result_gradient,
            weight_gradient_tensor,
            nonfinite_flag,
        )
        record_matrix_launch(_finite_phase)
    weight_gradient = torch_backend.admit_contiguous_tensor(weight_gradient_tensor)
    require_fresh_outputs((input_view, result_gradient), (weight_gradient,), "weight_gradient")
    return WeightGradientProductResult(
        weight_gradient,
        input_view.view_class,
        result_gradient.view_class,
        tile_choice,
    )


def _launch_weight_gradient(
    kernel_module: StridedProductKernelModule,
    input_view: TensorView,
    result_gradient: TensorView,
    weight_gradient_tensor: object,
    nonfinite_flag: object,
) -> TileChoiceEvidence:
    """Launch dW = dY^T X with swapped operand strides directly into fp32 storage."""

    batch_size, input_width = input_view.descriptor.shape_dimensions
    output_width = result_gradient.descriptor.shape_dimensions[1]
    input_strides = input_view.descriptor.strides_elements
    gradient_strides = result_gradient.descriptor.strides_elements
    # dW = dY^T X with the batch axis shared; NUMERICS-001 stores parameter gradients in fp32.
    return launch_strided_product(
        kernel_module,
        StridedProduct(
            StridedOperand(result_gradient, gradient_strides[1], gradient_strides[0]),
            StridedOperand(input_view, input_strides[1], input_strides[0]),
            None,
            weight_gradient_tensor,
            ElementDataType.FP32,
            nonfinite_flag,
            (output_width, input_width, batch_size),
        ),
    )


def _launch_backward(
    kernel_module: _DenseKernelModule,
    views: tuple[TensorView, TensorView, TensorView],
    tensors: _DenseBackwardTensors,
    finite_phase: NonfinitePhase | None,
) -> tuple[TileChoiceEvidence, TileChoiceEvidence]:
    input_view, weight, result_gradient = views
    batch_size, input_width = input_view.descriptor.shape_dimensions
    output_width = weight.descriptor.shape_dimensions[0]
    weight_strides = weight.descriptor.strides_elements
    gradient_strides = result_gradient.descriptor.strides_elements
    gradient_descriptor = result_gradient.descriptor
    with finite_checked_launch(
        kernel_module, tensors.nonfinite_flag, finite_phase, "dense_backward"
    ):
        # dX = dY W: W [output, input] is read as stored, with the output axis shared.
        input_gradient_tile = launch_strided_product(
            kernel_module,
            StridedProduct(
                StridedOperand(result_gradient, gradient_strides[0], gradient_strides[1]),
                StridedOperand(weight, weight_strides[1], weight_strides[0]),
                None,
                tensors.input_gradient,
                input_view.descriptor.element_dtype,
                tensors.nonfinite_flag,
                (batch_size, input_width, output_width),
            ),
        )
        weight_gradient_tile = _launch_weight_gradient(
            kernel_module,
            input_view,
            result_gradient,
            tensors.weight_gradient,
            tensors.nonfinite_flag,
        )
        kernel_module._dense_bias_gradient_kernel[(output_width,)](
            torch_backend._kernel_storage_tensor(result_gradient),
            tensors.bias_gradient,
            tensors.nonfinite_flag,
            batch_size,
            gradient_descriptor.storage_offset_elements,
            gradient_descriptor.strides_elements[0],
            gradient_descriptor.strides_elements[1],
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )
    return input_gradient_tile, weight_gradient_tile


def _require_common_route(views: tuple[TensorView, ...]) -> None:
    dtype = views[0].descriptor.element_dtype
    if dtype not in _SUPPORTED_ELEMENT_DATA_TYPES:
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_ELEMENT_DTYPE,
            "dense kernels implement only fp32 and bf16 compute-storage routes",
        )
    if any(view.descriptor.element_dtype is not dtype for view in views[1:]):
        raise KernelError(KernelErrorCode.DTYPE_MISMATCH, "dense operand dtypes must match exactly")
    require_device_views(views, _DEVICE_REFUSALS)


def _load_kernel_module() -> _DenseKernelModule:
    return cast(
        "_DenseKernelModule",
        load_device_module(
            lambda: importlib.import_module("kamerton_triton.kernels.dense._dense_triton"),
            "the Triton dense kernel module could not load",
        ),
    )


def _allocate(
    reference: TensorView,
    shape_dimensions: tuple[int, ...],
    element_dtype: ElementDataType,
) -> object:
    try:
        return torch_backend.allocate_tensor(reference, shape_dimensions, element_dtype)
    except (RuntimeError, MemoryError) as error:
        raise KernelError(
            KernelErrorCode.OUTPUT_ALLOCATION_FAILED,
            f"fresh dense output allocation failed: {error}",
        ) from error
