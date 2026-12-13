"""Allocation-only wrappers for project-owned Triton residual kernels."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Protocol, cast

from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.compile_policy import STRICT_ENABLE_FP_FUSION
from kamerton_triton.data_type import ElementDataType, TensorView, TensorViewClass

from .._launch_support import (
    POINTWISE_BLOCK_SIZE,
    DeviceRefusals,
    DirectExecutionResult,
    LaunchableKernel,
    launch_grid,
    load_device_module,
    require_device_views,
    require_fresh_outputs,
    require_view,
)
from .._nonfinite import (
    NonfinitePhase,
    finite_checked_launch,
    select_nonfinite_flag,
)
from ..errors import KernelError, KernelErrorCode

_RESIDUAL_RANK = 2
_SUPPORTED_ELEMENT_DATA_TYPES = frozenset((ElementDataType.FP32, ElementDataType.BF16))
_DEVICE_REFUSALS = DeviceRefusals(
    mismatch="residual operands must inhabit the same exact GPU device",
    device="CUDA/ROCm Torch device",
)


class _ResidualKernelModule(Protocol):
    _clear_flag_kernel: LaunchableKernel
    _residual_forward_kernel: LaunchableKernel
    _residual_backward_kernel: LaunchableKernel


@dataclass(frozen=True, slots=True)
class ResidualForwardResult(DirectExecutionResult):
    """One fresh residual stream plus exact direct-route observations."""

    next_residual_stream: TensorView
    residual_stream_view_class: TensorViewClass
    down_projection_view_class: TensorViewClass


@dataclass(frozen=True, slots=True)
class ResidualBackwardResult(DirectExecutionResult):
    """Two fresh gradient copies plus the exact direct-route observation."""

    residual_stream_gradient: TensorView
    down_projection_gradient: TensorView
    result_gradient_view_class: TensorViewClass


def residual_forward(
    residual_stream: TensorView,
    down_projection: TensorView,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> ResidualForwardResult:
    """Compute one fp32-evaluated residual addition on the GPU without materialization."""

    _require_rank_two(residual_stream, "residual_stream")
    _require_rank_two(down_projection, "down_projection")
    _require_same_shape(residual_stream, down_projection)
    _require_same_dtype(residual_stream, down_projection)
    _require_supported_dtype(residual_stream)
    require_device_views((residual_stream, down_projection), _DEVICE_REFUSALS)
    kernel_module = _load_kernel_module()

    result_tensor, nonfinite_flag = _allocate_result_and_flag(
        residual_stream,
        _finite_phase,
    )
    descriptor = residual_stream.descriptor
    down_descriptor = down_projection.descriptor
    with finite_checked_launch(kernel_module, nonfinite_flag, _finite_phase, "residual_forward"):
        kernel_module._residual_forward_kernel[launch_grid(descriptor.element_count)](
            torch_backend._kernel_storage_tensor(residual_stream),
            torch_backend._kernel_storage_tensor(down_projection),
            result_tensor,
            nonfinite_flag,
            descriptor.element_count,
            descriptor.shape_dimensions[1],
            descriptor.element_dtype is ElementDataType.BF16,
            descriptor.storage_offset_elements,
            descriptor.strides_elements[0],
            descriptor.strides_elements[1],
            down_descriptor.storage_offset_elements,
            down_descriptor.strides_elements[0],
            down_descriptor.strides_elements[1],
            block_size=POINTWISE_BLOCK_SIZE,
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )

    next_residual_stream = torch_backend.admit_contiguous_tensor(result_tensor)
    require_fresh_outputs((residual_stream, down_projection), (next_residual_stream,), "residual")
    return ResidualForwardResult(
        next_residual_stream,
        residual_stream.view_class,
        down_projection.view_class,
    )


def residual_backward(
    result_gradient: TensorView,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> ResidualBackwardResult:
    """Copy one residual gradient into two fresh GPU results without materialization."""

    _require_rank_two(result_gradient, "result_gradient")
    _require_supported_dtype(result_gradient)
    require_device_views((result_gradient,), _DEVICE_REFUSALS)
    kernel_module = _load_kernel_module()

    residual_tensor, nonfinite_flag = _allocate_result_and_flag(
        result_gradient,
        _finite_phase,
    )
    down_projection_tensor = _allocate_like(result_gradient)
    descriptor = result_gradient.descriptor
    with finite_checked_launch(kernel_module, nonfinite_flag, _finite_phase, "residual_backward"):
        kernel_module._residual_backward_kernel[launch_grid(descriptor.element_count)](
            torch_backend._kernel_storage_tensor(result_gradient),
            residual_tensor,
            down_projection_tensor,
            nonfinite_flag,
            descriptor.element_count,
            descriptor.shape_dimensions[1],
            descriptor.storage_offset_elements,
            descriptor.strides_elements[0],
            descriptor.strides_elements[1],
            block_size=POINTWISE_BLOCK_SIZE,
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )

    residual_stream_gradient = torch_backend.admit_contiguous_tensor(residual_tensor)
    down_projection_gradient = torch_backend.admit_contiguous_tensor(down_projection_tensor)
    require_fresh_outputs(
        (result_gradient,),
        (residual_stream_gradient, down_projection_gradient),
        "residual",
    )
    return ResidualBackwardResult(
        residual_stream_gradient,
        down_projection_gradient,
        result_gradient.view_class,
    )


def _require_rank_two(view: TensorView, role: str) -> None:
    require_view(view, role)
    if view.descriptor.rank != _RESIDUAL_RANK:
        raise KernelError(KernelErrorCode.RANK_MISMATCH, f"{role} must have rank two")


def _require_same_shape(left: TensorView, right: TensorView) -> None:
    if left.descriptor.shape_dimensions != right.descriptor.shape_dimensions:
        raise KernelError(
            KernelErrorCode.SHAPE_MISMATCH,
            "residual_stream and down_projection shapes must match exactly",
        )


def _require_same_dtype(left: TensorView, right: TensorView) -> None:
    if left.descriptor.element_dtype is not right.descriptor.element_dtype:
        raise KernelError(
            KernelErrorCode.DTYPE_MISMATCH,
            "residual_stream and down_projection dtypes must match exactly",
        )


def _require_supported_dtype(view: TensorView) -> None:
    if view.descriptor.element_dtype not in _SUPPORTED_ELEMENT_DATA_TYPES:
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_ELEMENT_DTYPE,
            "residual kernels implement only fp32 and bf16 compute-storage routes",
        )


def _load_kernel_module() -> _ResidualKernelModule:
    return cast(
        "_ResidualKernelModule",
        load_device_module(
            lambda: importlib.import_module("kamerton_triton.kernels.residual._residual_triton"),
            "the Triton residual kernel module could not load",
        ),
    )


def _allocate_like(view: TensorView) -> object:
    try:
        return torch_backend.allocate_like(view)
    except (RuntimeError, MemoryError) as error:
        raise KernelError(
            KernelErrorCode.OUTPUT_ALLOCATION_FAILED,
            f"fresh residual output allocation failed: {error}",
        ) from error


def _allocate_result_and_flag(
    view: TensorView,
    finite_phase: NonfinitePhase | None,
) -> tuple[object, object]:
    result = _allocate_like(view)
    return result, select_nonfinite_flag(view, finite_phase)
