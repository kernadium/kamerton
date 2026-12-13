"""Typed allocation, cache, and launch boundary for compound Triton SwiGLU."""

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
from ..errors import KernelErrorCode
from . import _activation_support as support
from ._activation_cache import (
    SwiGluForwardCache,
    claim_swiglu_cache,
    create_swiglu_cache,
    require_cache_route,
    require_swiglu_cache,
)


@dataclass(frozen=True, slots=True)
class SwiGluForwardResult(launch.DirectExecutionResult):
    """One stored gated activation and the exact retained raw operands."""

    gated_activation: TensorView
    cache: SwiGluForwardCache
    up_projection_view_class: TensorViewClass
    gate_projection_view_class: TensorViewClass


@dataclass(frozen=True, slots=True)
class SwiGluBackwardResult(launch.DirectExecutionResult):
    """Two fresh compound gradients and one direct-route observation."""

    up_projection_gradient: TensorView
    gate_gradient: TensorView
    result_gradient_view_class: TensorViewClass


def swiglu_forward(
    up_projection: TensorView,
    gate_projection: TensorView,
    scope: KernelExecutionScope,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> SwiGluForwardResult:
    """Evaluate up * gate * sigmoid(gate), storing only the compound output."""

    launch.require_scope(scope)
    gated_activation = swiglu_value(up_projection, gate_projection, _finite_phase=_finite_phase)
    cache = create_swiglu_cache(scope, up_projection, gate_projection)
    return SwiGluForwardResult(
        gated_activation,
        cache,
        up_projection.view_class,
        gate_projection.view_class,
    )


def swiglu_value(
    up_projection: TensorView,
    gate_projection: TensorView,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> TensorView:
    """Evaluate the same compound store without creating backward authority."""

    launch.require_rank(up_projection, 2, "up_projection")
    launch.require_rank(gate_projection, 2, "gate_projection")
    support.require_same_shape(
        up_projection,
        gate_projection,
        KernelErrorCode.DIMENSION_MISMATCH,
        "SwiGLU",
    )
    support.require_compute_route((up_projection, gate_projection), "SwiGLU")
    descriptor = up_projection.descriptor
    launch.require_extent(descriptor.shape_dimensions, "SwiGLU")
    kernel_module = support.load_kernel_module()
    tensors = support.allocate_private_tensors(
        up_projection,
        1,
        (up_projection, gate_projection),
        "swiglu_forward",
        _finite_phase,
    )
    _launch_forward(
        kernel_module,
        up_projection,
        gate_projection,
        tensors,
        _finite_phase,
    )
    gated_activation = torch_backend.admit_contiguous_tensor(tensors.outputs[0])
    launch.require_fresh_outputs(
        (up_projection, gate_projection),
        (gated_activation,),
        "SwiGLU",
    )
    return gated_activation


def swiglu_backward(
    cache: SwiGluForwardCache,
    result_gradient: TensorView,
    scope: KernelExecutionScope,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> SwiGluBackwardResult:
    """Consume matching raw operands and store each complete derivative once."""

    launch.require_scope(scope)
    forward_cache = require_swiglu_cache(cache, scope)
    up_projection = forward_cache.up_projection
    gate_projection = forward_cache.gate_projection
    require_cache_route((up_projection, gate_projection))
    launch.require_rank(result_gradient, 2, "result_gradient")
    support.require_same_shape(
        up_projection,
        result_gradient,
        KernelErrorCode.DIMENSION_MISMATCH,
        "SwiGLU backward",
    )
    support.require_compute_route(
        (up_projection, gate_projection, result_gradient),
        "SwiGLU backward",
    )
    launch.require_extent(up_projection.descriptor.shape_dimensions, "SwiGLU backward")
    claim_swiglu_cache(forward_cache, scope)
    kernel_module = support.load_kernel_module()
    tensors = support.allocate_private_tensors(
        up_projection,
        2,
        (up_projection, gate_projection, result_gradient),
        "swiglu_backward",
        _finite_phase,
    )
    _launch_backward(
        kernel_module,
        forward_cache,
        result_gradient,
        tensors,
        _finite_phase,
    )
    up_gradient = torch_backend.admit_contiguous_tensor(tensors.outputs[0])
    gate_gradient = torch_backend.admit_contiguous_tensor(tensors.outputs[1])
    launch.require_fresh_outputs(
        (up_projection, gate_projection, result_gradient),
        (up_gradient, gate_gradient),
        "SwiGLU backward",
    )
    return SwiGluBackwardResult(up_gradient, gate_gradient, result_gradient.view_class)


def _launch_forward(
    kernel_module: support.ActivationKernelModule,
    up_projection: TensorView,
    gate_projection: TensorView,
    tensors: support.PrivateLaunchTensors,
    finite_phase: NonfinitePhase | None,
) -> None:
    up_descriptor = up_projection.descriptor
    gate_descriptor = gate_projection.descriptor
    with finite_checked_launch(
        kernel_module, tensors.nonfinite_flag, finite_phase, "swiglu_forward"
    ):
        kernel_module._swiglu_forward_kernel[launch.launch_grid(up_descriptor.element_count)](
            torch_backend._kernel_storage_tensor(up_projection),
            torch_backend._kernel_storage_tensor(gate_projection),
            tensors.outputs[0],
            tensors.nonfinite_flag,
            tensors.layout_metadata[0],
            tensors.layout_metadata[1],
            up_descriptor.element_count,
            up_descriptor.element_dtype is ElementDataType.BF16,
            up_descriptor.storage_offset_elements,
            gate_descriptor.storage_offset_elements,
            block_size=launch.POINTWISE_BLOCK_SIZE,
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )


def _launch_backward(
    kernel_module: support.ActivationKernelModule,
    cache: SwiGluForwardCache,
    result_gradient: TensorView,
    tensors: support.PrivateLaunchTensors,
    finite_phase: NonfinitePhase | None,
) -> None:
    up_descriptor = cache.up_projection.descriptor
    gate_descriptor = cache.gate_projection.descriptor
    gradient_descriptor = result_gradient.descriptor
    with finite_checked_launch(
        kernel_module, tensors.nonfinite_flag, finite_phase, "swiglu_backward"
    ):
        kernel_module._swiglu_backward_kernel[launch.launch_grid(up_descriptor.element_count)](
            torch_backend._kernel_storage_tensor(cache.up_projection),
            torch_backend._kernel_storage_tensor(cache.gate_projection),
            torch_backend._kernel_storage_tensor(result_gradient),
            tensors.outputs[0],
            tensors.outputs[1],
            tensors.nonfinite_flag,
            tensors.layout_metadata[0],
            tensors.layout_metadata[1],
            tensors.layout_metadata[2],
            up_descriptor.element_count,
            up_descriptor.element_dtype is ElementDataType.BF16,
            up_descriptor.storage_offset_elements,
            gate_descriptor.storage_offset_elements,
            gradient_descriptor.storage_offset_elements,
            block_size=launch.POINTWISE_BLOCK_SIZE,
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )
