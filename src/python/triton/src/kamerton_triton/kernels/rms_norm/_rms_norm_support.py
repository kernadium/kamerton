"""Host-only validation and allocation support for the Triton RMSNorm boundary."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from functools import partial
from typing import Protocol, cast

from kamerton_python_shared.data_type.storage import require_positive_binary32_parameter

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import ElementDataType, TensorView

from .. import _launch_support as launch
from .._launch_support import LaunchableKernel, load_device_module
from .._nonfinite import NonfinitePhase, select_nonfinite_flag
from ..errors import KernelError, KernelErrorCode

_SUPPORTED_ELEMENT_DATA_TYPES = frozenset((ElementDataType.FP32, ElementDataType.BF16))
# Provenance measured_for_named_target: retained gfx1151 Triton launch geometry from
# src/triton/kamerton_triton/engine.py. Changing a cap changes the strict reduction tree
# and resolved route, so it requires new route evidence; no performance result is claimed
# by this source graft.
_MAXIMUM_ROW_BLOCK_WIDTH = 1024
_MAXIMUM_SCALE_GRADIENT_COLUMNS = 64
_MAXIMUM_SCALE_GRADIENT_ROWS = 128
_SCALE_GRADIENT_SPLIT_COUNT = 16
_SCALE_GRADIENT_SPLIT_MIN_BATCH = 256
_SCALE_GRADIENT_SPLIT_BLOCK_ROWS = 64
_DEVICE_REFUSALS = launch.DeviceRefusals(
    mismatch="RMSNorm operands must share one device", device="CUDA/ROCm Torch device"
)


class RmsNormKernelModule(Protocol):
    """Typed shape of the lazily imported Triton JIT module."""

    _clear_flag_kernel: LaunchableKernel
    _rms_norm_forward_kernel: LaunchableKernel
    _rms_norm_input_gradient_kernel: LaunchableKernel
    _rms_norm_scale_gradient_kernel: LaunchableKernel
    _rms_norm_scale_gradient_partial_kernel: LaunchableKernel
    _rms_norm_scale_gradient_finalize_kernel: LaunchableKernel


@dataclass(frozen=True, slots=True)
class ForwardTensors:
    """Private forward allocations withheld until strict execution succeeds."""

    normalized: object
    mean_square: object
    inverse_root_mean_square: object
    epsilon: object
    nonfinite_flag: object


@dataclass(frozen=True, slots=True)
class BackwardTensors:
    """Private backward allocations withheld until strict execution succeeds."""

    input_gradient: object
    scale_gradient: object
    nonfinite_flag: object
    scale_gradient_partials: object | None = None


def require_compute_epsilon(value: object) -> float:
    return require_positive_binary32_parameter(
        value,
        partial(
            KernelError,
            KernelErrorCode.INVALID_EPSILON,
            "RMSNorm epsilon must be finite, positive, and representable in fp32",
        ),
    )


def require_compute_route(views: tuple[TensorView, ...]) -> None:
    """Require one monomorphic fp32 or bf16 manual-core route."""

    dtype = views[0].descriptor.element_dtype
    if dtype not in _SUPPORTED_ELEMENT_DATA_TYPES:
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_ELEMENT_DTYPE,
            "RMSNorm kernels implement only fp32 and bf16 compute-storage routes",
        )
    if any(view.descriptor.element_dtype is not dtype for view in views[1:]):
        raise KernelError(KernelErrorCode.DTYPE_MISMATCH, "RMSNorm compute dtypes must match")
    require_device_route(views)


def require_device_route(views: tuple[TensorView, ...]) -> None:
    """Require common executable device storage without framework autograd."""

    launch.require_device_views(views, _DEVICE_REFUSALS)


def require_extent(shape_dimensions: tuple[int, ...]) -> None:
    """Refuse output extents that do not fit the governed unsigned-64 domain."""

    launch.require_extent(shape_dimensions, "RMSNorm")


def load_kernel_module() -> RmsNormKernelModule:
    """Lazily load device IR without weakening the facade import firewall."""

    return cast(
        "RmsNormKernelModule",
        load_device_module(
            lambda: importlib.import_module("kamerton_triton.kernels.rms_norm._rms_norm_triton"),
            "the Triton RMSNorm kernel module could not load",
        ),
    )


def allocate_forward_tensors(
    reference: TensorView,
    shape: tuple[int, int],
    epsilon: float,
    finite_phase: NonfinitePhase | None = None,
    *,
    retain_statistics: bool = True,
) -> ForwardTensors:
    """Allocate the result and only the explicitly retained backward statistics."""

    batch_size, model_width = shape
    try:
        return ForwardTensors(
            torch_backend.allocate_tensor(
                reference,
                (batch_size, model_width),
                reference.descriptor.element_dtype,
            ),
            torch_backend.allocate_tensor(reference, (batch_size,), ElementDataType.FP32)
            if retain_statistics
            else None,
            torch_backend.allocate_tensor(reference, (batch_size,), ElementDataType.FP32)
            if retain_statistics
            else None,
            torch_backend.bind_fp32_scalar(reference, epsilon),
            select_nonfinite_flag(reference, finite_phase),
        )
    except KernelError:
        raise
    except (RuntimeError, MemoryError) as error:
        raise KernelError(
            KernelErrorCode.OUTPUT_ALLOCATION_FAILED,
            f"fresh RMSNorm forward allocation failed: {error}",
        ) from error


def allocate_backward_tensors(
    reference: TensorView,
    batch_size: int,
    model_width: int,
    finite_phase: NonfinitePhase | None = None,
) -> BackwardTensors:
    """Allocate the two gradients and strict flag privately."""

    try:
        partials = (
            torch_backend.allocate_tensor(
                reference,
                (_SCALE_GRADIENT_SPLIT_COUNT, model_width),
                ElementDataType.FP32,
            )
            if scale_gradient_split_count(batch_size) > 1
            else None
        )
        return BackwardTensors(
            torch_backend.allocate_tensor(
                reference,
                (batch_size, model_width),
                reference.descriptor.element_dtype,
            ),
            torch_backend.allocate_tensor(reference, (model_width,), ElementDataType.FP32),
            select_nonfinite_flag(reference, finite_phase),
            partials,
        )
    except KernelError:
        raise
    except (RuntimeError, MemoryError) as error:
        raise KernelError(
            KernelErrorCode.OUTPUT_ALLOCATION_FAILED,
            f"fresh RMSNorm backward allocation failed: {error}",
        ) from error


def require_fresh_outputs(
    inputs: tuple[TensorView, ...],
    outputs: tuple[TensorView, ...],
) -> None:
    """Require ordinary outputs to own pairwise-distinct fresh storage."""

    launch.require_fresh_outputs(inputs, outputs, "RMSNorm")


def block_width_for_row(width: int) -> int:
    """Return the fixed power-of-two row tile, capped at 1024 columns."""

    block_width = 1
    while block_width < width and block_width < _MAXIMUM_ROW_BLOCK_WIDTH:
        block_width *= 2
    return block_width


def scale_gradient_split_count(batch_size: int) -> int:
    """Return fixed deterministic row-split count (16 for large batches, 1 otherwise)."""

    return _SCALE_GRADIENT_SPLIT_COUNT if batch_size >= _SCALE_GRADIENT_SPLIT_MIN_BATCH else 1


def scale_gradient_tile(batch_size: int, model_width: int) -> tuple[int, int]:
    """Return fixed bounded column and row tiles for the atomics-free reduction."""

    max_rows = (
        _SCALE_GRADIENT_SPLIT_BLOCK_ROWS
        if scale_gradient_split_count(batch_size) > 1
        else _MAXIMUM_SCALE_GRADIENT_ROWS
    )
    return (
        min(_MAXIMUM_SCALE_GRADIENT_COLUMNS, block_width_for_row(model_width)),
        min(max_rows, block_width_for_row(batch_size)),
    )


def ceil_div(dividend: int, divisor: int) -> int:
    """Return exact positive integer ceiling division."""

    return (dividend + divisor - 1) // divisor
