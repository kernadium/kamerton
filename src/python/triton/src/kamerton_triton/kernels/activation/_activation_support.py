"""Shared host-only validation and allocation for SiLU and SwiGLU."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Protocol, cast

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import (
    ElementDataType,
    TensorView,
)

from .._launch_support import (
    LaunchableKernel,
    bind_layout_metadata,
    load_device_module,
    require_device_route,
    require_view,
)
from .._nonfinite import NonfinitePhase, select_nonfinite_flag
from ..errors import KernelError, KernelErrorCode

_SUPPORTED_ELEMENT_DATA_TYPES = frozenset((ElementDataType.FP32, ElementDataType.BF16))


class ActivationKernelModule(Protocol):
    """Typed lazy-import surface for the dedicated activation device kernels."""

    _clear_flag_kernel: LaunchableKernel
    _silu_forward_kernel: LaunchableKernel
    _silu_backward_kernel: LaunchableKernel
    _swiglu_forward_kernel: LaunchableKernel
    _swiglu_backward_kernel: LaunchableKernel


@dataclass(frozen=True, slots=True)
class PrivateLaunchTensors:
    """Unpublished outputs, strict flag, and descriptor-derived device metadata."""

    outputs: tuple[object, ...]
    nonfinite_flag: object
    layout_metadata: tuple[object, ...]


def require_nonempty(view: TensorView, role: str) -> None:
    """Require a non-scalar shape_S operand."""

    require_view(view, role)
    if view.descriptor.rank == 0:
        raise KernelError(KernelErrorCode.EMPTY_SHAPE, f"{role} must have a nonempty shape")


def require_same_shape(
    left: TensorView,
    right: TensorView,
    code: KernelErrorCode,
    operation: str,
) -> None:
    """Require identical logical dimensions with the operator-owned error identity."""

    if left.descriptor.shape_dimensions != right.descriptor.shape_dimensions:
        raise KernelError(code, f"{operation} operand dimensions differ")


def require_compute_route(views: tuple[TensorView, ...], operation: str) -> None:
    """Require one monomorphic fp32 or bf16 manual-core GPU route."""

    dtype = views[0].descriptor.element_dtype
    if dtype not in _SUPPORTED_ELEMENT_DATA_TYPES:
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_ELEMENT_DTYPE,
            f"{operation} implements only fp32 and bf16 compute-storage routes",
        )
    if any(view.descriptor.element_dtype is not dtype for view in views[1:]):
        raise KernelError(KernelErrorCode.DTYPE_MISMATCH, f"{operation} dtypes must match")
    require_device_route(views, operation)


def load_kernel_module() -> ActivationKernelModule:
    """Lazily load project-owned device IR without weakening the import firewall."""

    return cast(
        "ActivationKernelModule",
        load_device_module(
            lambda: importlib.import_module(
                "kamerton_triton.kernels.activation._activation_triton"
            ),
            "the Triton activation kernel module could not load",
        ),
    )


def allocate_private_tensors(
    reference: TensorView,
    output_count: int,
    layout_views: tuple[TensorView, ...],
    operation: str,
    finite_phase: NonfinitePhase | None = None,
) -> PrivateLaunchTensors:
    """Allocate fresh results, one strict flag, and read-only layout metadata."""

    descriptor = reference.descriptor
    try:
        outputs = tuple(
            torch_backend.allocate_tensor(
                reference,
                descriptor.shape_dimensions,
                descriptor.element_dtype,
            )
            for _output_index in range(output_count)
        )
        metadata = tuple(bind_layout_metadata(view) for view in layout_views)
        return PrivateLaunchTensors(
            outputs,
            select_nonfinite_flag(reference, finite_phase),
            metadata,
        )
    except KernelError:
        raise
    except (MemoryError, RuntimeError) as error:
        raise KernelError(
            KernelErrorCode.OUTPUT_ALLOCATION_FAILED,
            f"fresh {operation} launch allocation failed: {error}",
        ) from error
