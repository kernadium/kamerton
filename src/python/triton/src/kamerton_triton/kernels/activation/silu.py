"""Typed allocation, cache, and launch boundary for project-owned Triton SiLU."""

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
    SiluForwardCache,
    claim_silu_cache,
    create_silu_cache,
    require_cache_route,
    require_silu_cache,
)


@dataclass(frozen=True, slots=True)
class SiluForwardResult(launch.DirectExecutionResult):
    """One stored SiLU activation and its exact matching input cache."""

    silu_gate: TensorView
    cache: SiluForwardCache
    gate_projection_view_class: TensorViewClass


@dataclass(frozen=True, slots=True)
class SiluBackwardResult(launch.DirectExecutionResult):
    """One fresh gate-projection gradient and its direct-route observation."""

    input_gradient: TensorView
    result_gradient_view_class: TensorViewClass


def silu_forward(
    gate_projection: TensorView,
    scope: KernelExecutionScope,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> SiluForwardResult:
    """Evaluate stable fp32 SiLU and perform its declared compute-mode store."""

    launch.require_scope(scope)
    support.require_nonempty(gate_projection, "gate_projection")
    support.require_compute_route((gate_projection,), "SiLU")
    descriptor = gate_projection.descriptor
    launch.require_extent(descriptor.shape_dimensions, "SiLU")
    kernel_module = support.load_kernel_module()
    tensors = support.allocate_private_tensors(
        gate_projection,
        1,
        (gate_projection,),
        "silu_forward",
        _finite_phase,
    )
    _launch_forward(kernel_module, gate_projection, tensors, _finite_phase)
    silu_gate = torch_backend.admit_contiguous_tensor(tensors.outputs[0])
    launch.require_fresh_outputs((gate_projection,), (silu_gate,), "SiLU")
    cache = create_silu_cache(scope, gate_projection)
    return SiluForwardResult(silu_gate, cache, gate_projection.view_class)


def silu_backward(
    cache: SiluForwardCache,
    result_gradient: TensorView,
    scope: KernelExecutionScope,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> SiluBackwardResult:
    """Consume matching SiLU state and evaluate its stable analytic derivative."""

    launch.require_scope(scope)
    forward_cache = require_silu_cache(cache, scope)
    gate_projection = forward_cache.gate_projection
    require_cache_route((gate_projection,))
    launch.require_view(result_gradient, "result_gradient")
    support.require_same_shape(
        gate_projection,
        result_gradient,
        KernelErrorCode.SHAPE_MISMATCH,
        "SiLU backward",
    )
    support.require_compute_route((gate_projection, result_gradient), "SiLU backward")
    launch.require_extent(gate_projection.descriptor.shape_dimensions, "SiLU backward")
    claim_silu_cache(forward_cache, scope)
    kernel_module = support.load_kernel_module()
    tensors = support.allocate_private_tensors(
        gate_projection,
        1,
        (gate_projection, result_gradient),
        "silu_backward",
        _finite_phase,
    )
    _launch_backward(
        kernel_module,
        gate_projection,
        result_gradient,
        tensors,
        _finite_phase,
    )
    input_gradient = torch_backend.admit_contiguous_tensor(tensors.outputs[0])
    launch.require_fresh_outputs(
        (gate_projection, result_gradient),
        (input_gradient,),
        "SiLU backward",
    )
    return SiluBackwardResult(input_gradient, result_gradient.view_class)


def _launch_forward(
    kernel_module: support.ActivationKernelModule,
    gate_projection: TensorView,
    tensors: support.PrivateLaunchTensors,
    finite_phase: NonfinitePhase | None,
) -> None:
    descriptor = gate_projection.descriptor
    with finite_checked_launch(kernel_module, tensors.nonfinite_flag, finite_phase, "silu_forward"):
        kernel_module._silu_forward_kernel[launch.launch_grid(descriptor.element_count)](
            torch_backend._kernel_storage_tensor(gate_projection),
            tensors.outputs[0],
            tensors.nonfinite_flag,
            tensors.layout_metadata[0],
            descriptor.element_count,
            descriptor.element_dtype is ElementDataType.BF16,
            descriptor.storage_offset_elements,
            descriptor.rank,
            block_size=launch.POINTWISE_BLOCK_SIZE,
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )


def _launch_backward(
    kernel_module: support.ActivationKernelModule,
    gate_projection: TensorView,
    result_gradient: TensorView,
    tensors: support.PrivateLaunchTensors,
    finite_phase: NonfinitePhase | None,
) -> None:
    gate_descriptor = gate_projection.descriptor
    gradient_descriptor = result_gradient.descriptor
    with finite_checked_launch(
        kernel_module, tensors.nonfinite_flag, finite_phase, "silu_backward"
    ):
        kernel_module._silu_backward_kernel[launch.launch_grid(gate_descriptor.element_count)](
            torch_backend._kernel_storage_tensor(gate_projection),
            torch_backend._kernel_storage_tensor(result_gradient),
            tensors.outputs[0],
            tensors.nonfinite_flag,
            tensors.layout_metadata[0],
            tensors.layout_metadata[1],
            gate_descriptor.element_count,
            gate_descriptor.element_dtype is ElementDataType.BF16,
            gate_descriptor.storage_offset_elements,
            gradient_descriptor.storage_offset_elements,
            gate_descriptor.rank,
            block_size=launch.POINTWISE_BLOCK_SIZE,
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )
