"""Host-only validation and allocation for Triton mean-squared error."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Protocol, cast

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import (
    ElementDataType,
    TensorView,
    TensorViewError,
    TensorViewErrorCode,
)
from kamerton_triton.data_type.layout import MAXIMUM_UNSIGNED_64

from .._launch_support import (
    DeviceRefusals,
    LaunchableKernel,
    bind_layout_metadata,
    load_device_module,
    require_device_views,
    require_view,
)
from .._nonfinite import NonfinitePhase, select_nonfinite_flag
from ..errors import KernelError, KernelErrorCode

_SUPPORTED_COMPUTE_DTYPES = frozenset((ElementDataType.FP32, ElementDataType.BF16))
# Provenance measured_for_named_target: retained gfx1151 flat Triton geometry in
# src/triton/kamerton_triton/engine.py. It fixes reduction identity here; no speed claim is made.
# The pointwise backward uses the shared POINTWISE_BLOCK_SIZE of the same provenance.
REDUCTION_BLOCK_SIZE = 1024
_DEVICE_REFUSALS = DeviceRefusals(
    mismatch="mean-squared-error operands must share one exact device", device="CUDA/ROCm device"
)


class MeanSquaredErrorKernelModule(Protocol):
    """Typed lazy-import surface for the three dedicated device kernels."""

    _clear_flag_kernel: LaunchableKernel
    _mean_squared_error_partial_kernel: LaunchableKernel
    _mean_squared_error_finalize_kernel: LaunchableKernel
    _mean_squared_error_backward_kernel: LaunchableKernel


@dataclass(frozen=True, slots=True)
class ForwardTensors:
    """Private forward reduction storage withheld until the strict barrier."""

    loss: object
    partial_sums: object
    nonfinite_flag: object
    prediction_layout: object
    target_layout: object
    finite_phase: NonfinitePhase | None


@dataclass(frozen=True, slots=True)
class BackwardTensors:
    """Private gradient storage withheld until the strict barrier."""

    prediction_gradient: object
    nonfinite_flag: object
    prediction_layout: object
    target_layout: object
    finite_phase: NonfinitePhase | None


def require_direct_pair(prediction: TensorView, target: TensorView) -> None:
    """Reauthenticate both direct operands before reading detached descriptors."""

    require_view(prediction, "prediction")
    require_view(target, "target")
    require_pair_contract(prediction, target)


def require_pair_contract(prediction: TensorView, target: TensorView) -> None:
    """Require identical nonempty logical shapes after binding authentication."""

    prediction_shape = prediction.descriptor.shape_dimensions
    if prediction_shape != target.descriptor.shape_dimensions:
        raise KernelError(
            KernelErrorCode.SHAPE_MISMATCH,
            "mean-squared-error prediction and target dimensions differ",
        )
    if not prediction_shape:
        raise KernelError(
            KernelErrorCode.EMPTY_SHAPE,
            "mean-squared-error prediction and target must have a nonempty shape",
        )


def require_compute_pair(prediction: TensorView, target: TensorView) -> None:
    """Require one monomorphic fp32 or bf16 prediction/target route."""

    dtype = prediction.descriptor.element_dtype
    if dtype not in _SUPPORTED_COMPUTE_DTYPES:
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_ELEMENT_DTYPE,
            "mean-squared-error implements only fp32 and bf16 compute-storage routes",
        )
    if target.descriptor.element_dtype is not dtype:
        raise KernelError(
            KernelErrorCode.DTYPE_MISMATCH,
            "mean-squared-error prediction and target dtypes must match",
        )
    require_device_route((prediction, target))


def require_loss_gradient(loss_gradient: TensorView, prediction: TensorView) -> None:
    """Require the separately stored rank-zero fp32 upstream gradient route."""

    require_view(loss_gradient, "loss_gradient")
    descriptor = loss_gradient.descriptor
    if descriptor.rank != 0:
        raise KernelError(
            KernelErrorCode.SHAPE_MISMATCH,
            "mean-squared-error loss gradient must be a rank-zero scalar",
        )
    if descriptor.element_dtype is not ElementDataType.FP32:
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_ELEMENT_DTYPE,
            "mean-squared-error loss gradient must use fp32 storage",
        )
    require_device_route((prediction, loss_gradient))


def require_device_route(views: tuple[TensorView, ...]) -> None:
    """Require one executable device and forbid framework-owned autograd."""

    require_device_views(views, _DEVICE_REFUSALS)


def require_element_count(view: TensorView) -> int:
    """Return one nonzero governed unsigned-64 element count."""

    try:
        element_count = view.descriptor.element_count
    except TensorViewError as error:
        if error.code is not TensorViewErrorCode.ADDRESS_OVERFLOW:
            raise
        raise KernelError(
            KernelErrorCode.ELEMENT_COUNT_OVERFLOW,
            "mean-squared-error element count overflowed unsigned-64 extent",
        ) from error
    if not 1 <= element_count <= MAXIMUM_UNSIGNED_64:
        raise KernelError(
            KernelErrorCode.ELEMENT_COUNT_OVERFLOW,
            "mean-squared-error element count is outside unsigned-64 extent",
        )
    return element_count


def load_kernel_module() -> MeanSquaredErrorKernelModule:
    """Lazily load project-owned device IR without weakening the import firewall."""

    return cast(
        "MeanSquaredErrorKernelModule",
        load_device_module(
            lambda: importlib.import_module(
                "kamerton_triton.kernels.mean_squared_error._mean_squared_error_triton"
            ),
            "the Triton mean-squared-error kernel module could not load",
        ),
    )


def allocate_forward_tensors(
    prediction: TensorView,
    target: TensorView,
    element_count: int,
    finite_phase: NonfinitePhase | None = None,
) -> ForwardTensors:
    """Allocate scalar loss, deterministic partials, status, and layout metadata."""

    partial_count = partial_count_for(element_count)
    try:
        return ForwardTensors(
            torch_backend.allocate_tensor(prediction, (), ElementDataType.FP32),
            torch_backend.allocate_tensor(prediction, (partial_count,), ElementDataType.FP32),
            select_nonfinite_flag(prediction, finite_phase),
            bind_layout_metadata(prediction),
            bind_layout_metadata(target),
            finite_phase,
        )
    except KernelError:
        raise
    except (MemoryError, RuntimeError) as error:
        raise KernelError(
            KernelErrorCode.OUTPUT_ALLOCATION_FAILED,
            f"fresh mean_squared_error_forward allocation failed: {error}",
        ) from error


def allocate_backward_tensors(
    prediction: TensorView,
    target: TensorView,
    finite_phase: NonfinitePhase | None = None,
) -> BackwardTensors:
    """Allocate the fresh gradient, strict status, and retained layout metadata."""

    descriptor = prediction.descriptor
    try:
        return BackwardTensors(
            torch_backend.allocate_tensor(
                prediction,
                descriptor.shape_dimensions,
                descriptor.element_dtype,
            ),
            select_nonfinite_flag(prediction, finite_phase),
            bind_layout_metadata(prediction),
            bind_layout_metadata(target),
            finite_phase,
        )
    except KernelError:
        raise
    except (MemoryError, RuntimeError) as error:
        raise KernelError(
            KernelErrorCode.OUTPUT_ALLOCATION_FAILED,
            f"fresh mean_squared_error_backward allocation failed: {error}",
        ) from error


def require_fresh_output(
    inputs: tuple[TensorView, ...],
    output: TensorView,
    operation: str,
) -> None:
    """Require one output allocation that aliases no borrowed operand."""

    output_identity = output.descriptor.storage_identity
    if any(view.descriptor.storage_identity == output_identity for view in inputs):
        raise KernelError(
            KernelErrorCode.OUTPUT_ALIASING,
            f"ordinary {operation} output must be fresh and nonaliasing",
        )


def partial_count_for(element_count: int) -> int:
    """Return the fixed number of first-stage reduction programs."""

    return (element_count + REDUCTION_BLOCK_SIZE - 1) // REDUCTION_BLOCK_SIZE
