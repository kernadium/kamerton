"""Host validation and private allocation for Triton softmax cross entropy."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Protocol, cast

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import ElementDataType, TensorView

from .. import _launch_support as launch
from .._launch_support import LaunchableKernel, load_device_module
from .._nonfinite import NonfinitePhase, select_nonfinite_flag
from ..errors import KernelError, KernelErrorCode

_SUPPORTED_COMPUTE_DTYPES = frozenset((ElementDataType.FP32, ElementDataType.BF16))
_LOGITS_RANK = 2
_CLASS_INDEX_RANK = 1
_LOSS_GRADIENT_RANK = 0


class SoftmaxCrossEntropyKernelModule(Protocol):
    """Typed lazy-import surface for the four dedicated device kernels."""

    _clear_flag_kernel: LaunchableKernel
    _validate_class_index_kernel: LaunchableKernel
    _softmax_cross_entropy_forward_row_kernel: LaunchableKernel
    _softmax_cross_entropy_loss_finalize_kernel: LaunchableKernel
    _softmax_cross_entropy_backward_kernel: LaunchableKernel


@dataclass(frozen=True, slots=True)
class ForwardTensors:
    """Private forward outputs, ordered row losses, and typed status flags."""

    loss: object
    softmax_probability: object
    row_losses: object
    nonfinite_flag: object
    class_index_flag: object
    finite_phase: NonfinitePhase | None


@dataclass(frozen=True, slots=True)
class BackwardTensors:
    """Private logits gradient and typed status flags."""

    logits_gradient: object
    nonfinite_flag: object
    class_index_flag: object
    finite_phase: NonfinitePhase | None
    logits_dtype: ElementDataType


def require_forward_pair(logits: TensorView, class_index: TensorView) -> None:
    """Reauthenticate and validate the frozen forward shape relation."""

    launch.require_view(logits, "logits")
    launch.require_view(class_index, "class_index")
    if logits.descriptor.rank != _LOGITS_RANK or class_index.descriptor.rank != _CLASS_INDEX_RANK:
        raise KernelError(
            KernelErrorCode.RANK_MISMATCH,
            "softmax-cross-entropy logits and class index have the wrong rank",
        )
    if logits.descriptor.shape_dimensions[0] != class_index.descriptor.shape_dimensions[0]:
        raise KernelError(
            KernelErrorCode.DIMENSION_MISMATCH,
            "softmax-cross-entropy class-index length differs from batch size",
        )


def require_compute_route(logits: TensorView, class_index: TensorView) -> None:
    """Require fp32-or-bf16 logits and exact uint32 class indices."""

    if (
        logits.descriptor.element_dtype not in _SUPPORTED_COMPUTE_DTYPES
        or class_index.descriptor.element_dtype is not ElementDataType.UINT32
    ):
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE,
            "softmax-cross-entropy requires fp32-or-bf16 values and uint32 targets",
        )
    launch.require_device_route((logits, class_index), "softmax_cross_entropy")


def require_retained_pair(probability: TensorView, class_index: TensorView) -> None:
    """Validate reauthenticated cache descriptors and their executable route."""

    if (
        probability.descriptor.rank != _LOGITS_RANK
        or class_index.descriptor.rank != _CLASS_INDEX_RANK
        or probability.descriptor.shape_dimensions[0] != class_index.descriptor.shape_dimensions[0]
    ):
        raise KernelError(
            KernelErrorCode.STALE_OR_MISSING_CACHE,
            "softmax-cross-entropy cache shape contract changed",
        )
    require_compute_route(probability, class_index)
    if probability.descriptor.element_dtype is not ElementDataType.FP32:
        raise KernelError(KernelErrorCode.DTYPE_MISMATCH, "softmax statistics must remain fp32")


def require_loss_gradient(loss_gradient: TensorView, probability: TensorView) -> None:
    """Require one direct rank-zero fp32 upstream gradient on the cached device."""

    launch.require_view(loss_gradient, "loss_gradient")
    descriptor = loss_gradient.descriptor
    if descriptor.rank != _LOSS_GRADIENT_RANK:
        raise KernelError(
            KernelErrorCode.RANK_MISMATCH,
            "softmax-cross-entropy loss gradient must be rank zero",
        )
    if descriptor.element_dtype is not ElementDataType.FP32:
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE,
            "softmax-cross-entropy loss gradient must use fp32 storage",
        )
    launch.require_device_route((probability, loss_gradient), "softmax_cross_entropy_backward")


def require_extent(shape_dimensions: tuple[int, ...]) -> None:
    """Refuse output extents outside the governed unsigned-64 domain."""

    launch.require_extent(shape_dimensions, "softmax_cross_entropy")


def load_kernel_module() -> SoftmaxCrossEntropyKernelModule:
    """Lazily load project-owned device IR without weakening the import firewall."""

    return cast(
        "SoftmaxCrossEntropyKernelModule",
        load_device_module(
            lambda: importlib.import_module(
                "kamerton_triton.kernels.softmax_cross_entropy._softmax_cross_entropy_triton"
            ),
            "the Triton softmax-cross-entropy module could not load",
        ),
    )


def allocate_forward_tensors(
    logits: TensorView,
    batch_size: int,
    output_width: int,
    finite_phase: NonfinitePhase | None = None,
    *,
    retain_probability: bool = True,
) -> ForwardTensors:
    """Allocate loss reduction and explicitly requested backward probabilities."""

    try:
        return ForwardTensors(
            torch_backend.allocate_tensor(logits, (), ElementDataType.FP32),
            torch_backend.allocate_tensor(
                logits,
                (batch_size, output_width),
                ElementDataType.FP32,
            )
            if retain_probability
            else None,
            torch_backend.allocate_tensor(logits, (batch_size,), ElementDataType.FP32),
            select_nonfinite_flag(logits, finite_phase),
            torch_backend.allocate_control_flag(logits),
            finite_phase,
        )
    except KernelError:
        raise
    except (MemoryError, RuntimeError) as error:
        raise KernelError(
            KernelErrorCode.OUTPUT_ALLOCATION_FAILED,
            f"fresh softmax_cross_entropy_forward allocation failed: {error}",
        ) from error


def allocate_backward_tensors(
    probability: TensorView,
    logits_dtype: ElementDataType,
    finite_phase: NonfinitePhase | None = None,
) -> BackwardTensors:
    """Allocate one fresh logits gradient and both private status flags."""

    descriptor = probability.descriptor
    try:
        return BackwardTensors(
            torch_backend.allocate_tensor(
                probability,
                descriptor.shape_dimensions,
                logits_dtype,
            ),
            select_nonfinite_flag(probability, finite_phase),
            torch_backend.allocate_control_flag(probability),
            finite_phase,
            logits_dtype,
        )
    except KernelError:
        raise
    except (MemoryError, RuntimeError) as error:
        raise KernelError(
            KernelErrorCode.OUTPUT_ALLOCATION_FAILED,
            f"fresh softmax_cross_entropy_backward allocation failed: {error}",
        ) from error


def require_class_indices(class_index_flag: object) -> None:
    """Translate device target preflight into the target-specific typed refusal."""

    if torch_backend.read_control_flag(class_index_flag) != 0:
        raise KernelError(
            KernelErrorCode.CLASS_INDEX_OUT_OF_RANGE,
            "every class index must be less than the output width",
        )


def require_fresh_outputs(
    inputs: tuple[TensorView, ...],
    outputs: tuple[TensorView, ...],
    operation: str,
) -> None:
    """Require fresh outputs that are mutually distinct from all inputs."""

    launch.require_fresh_outputs(inputs, outputs, operation)
