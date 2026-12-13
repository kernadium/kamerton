"""Explicit phase-owned aggregation for Triton nonfinite status."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Never, Protocol, final

from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.compile_policy import STRICT_ENABLE_FP_FUSION
from kamerton_triton.data_type import TensorView, TensorViewError

from ._launch_support import LaunchableKernel, typed_failures
from .errors import KernelError, KernelErrorCode


class ClearFlagKernelModule(Protocol):
    """Minimum project-owned device-IR surface needed to initialize status."""

    _clear_flag_kernel: LaunchableKernel


@final
class NonfinitePhase:
    """One engine-owned device flag whose status is read exactly at phase completion."""

    __slots__ = ("_anchor", "_completed", "_flag", "_projection_count", "_started")

    _anchor: TensorView
    _completed: bool
    _flag: object
    _started: bool
    _projection_count: int

    def __init__(self) -> None:
        raise TypeError("nonfinite phases are created only by the internal factory")

    @classmethod
    def _create(cls, anchor: TensorView, flag: object) -> NonfinitePhase:
        phase = object.__new__(cls)
        phase._anchor = anchor
        phase._flag = flag
        phase._started = False
        phase._completed = False
        phase._projection_count = 0
        return phase

    @property
    def projection_count(self) -> int:
        """Successful actual matrix launches in this bounded operation, not requested work."""
        return self._projection_count


def record_matrix_launch(phase: NonfinitePhase | None) -> None:
    """Called only after the low-level matrix kernel launch returns successfully."""
    if phase is not None:
        _require_active_phase(phase)
        phase._projection_count += 1


def begin_nonfinite_phase(reference: TensorView) -> NonfinitePhase:
    """Allocate one private status flag without performing a host-visible read."""

    if type(reference) is not TensorView:
        raise TypeError("nonfinite phase reference must be an exact TensorView")
    try:
        torch_backend.reauthenticate_view(reference)
        flag = torch_backend.allocate_control_flag(reference)
    except (MemoryError, RuntimeError, TensorViewError) as error:
        raise KernelError(
            KernelErrorCode.OUTPUT_ALLOCATION_FAILED,
            f"nonfinite phase allocation failed: {error}",
        ) from error
    return NonfinitePhase._create(reference, flag)


def select_nonfinite_flag(
    reference: TensorView,
    phase: NonfinitePhase | None,
) -> object:
    """Select fresh standalone status or the active same-device phase status."""

    if phase is None:
        try:
            return torch_backend.allocate_control_flag(reference)
        except (MemoryError, RuntimeError) as error:
            raise KernelError(
                KernelErrorCode.OUTPUT_ALLOCATION_FAILED,
                f"nonfinite flag allocation failed: {error}",
            ) from error
    _require_active_phase(phase)
    try:
        torch_backend.reauthenticate_view(phase._anchor)
        torch_backend.reauthenticate_view(reference)
        same_device = torch_backend.same_device(phase._anchor, reference)
    except (RuntimeError, TensorViewError) as error:
        raise KernelError(
            KernelErrorCode.KERNEL_EXECUTION_FAILED,
            f"nonfinite phase device authentication failed: {error}",
        ) from error
    if not same_device:
        raise KernelError(
            KernelErrorCode.DEVICE_MISMATCH,
            "nonfinite phase operands changed device",
        )
    return phase._flag


def initialize_nonfinite_flag(
    kernel_module: ClearFlagKernelModule,
    nonfinite_flag: object,
    phase: NonfinitePhase | None,
) -> None:
    """Clear standalone status every call, or phase status only before its first launch."""

    if phase is None:
        kernel_module._clear_flag_kernel[(1,)](
            nonfinite_flag, enable_fp_fusion=STRICT_ENABLE_FP_FUSION
        )
        return
    _require_phase_flag(phase, nonfinite_flag)
    if not phase._started:
        kernel_module._clear_flag_kernel[(1,)](
            nonfinite_flag, enable_fp_fusion=STRICT_ENABLE_FP_FUSION
        )
        phase._started = True


def require_finite_or_defer(
    nonfinite_flag: object,
    phase: NonfinitePhase | None,
    operation: str,
) -> None:
    """Keep standalone rejection immediate while deferring an engine phase's one read."""

    if phase is None:
        _read_and_require_finite(nonfinite_flag, operation)
        return
    _require_phase_flag(phase, nonfinite_flag)
    if not phase._started:
        _refuse_invalid_phase("nonfinite phase has no executed device launch")


@contextmanager
def finite_checked_launch(
    kernel_module: ClearFlagKernelModule,
    nonfinite_flag: object,
    phase: NonfinitePhase | None,
    operation: str,
) -> Iterator[None]:
    """Clear the status flag, run the launch block, then read the flag or defer it to the phase.

    The finite check runs only after the block returns: a failed block skips it. A failure of
    any step that is not a KernelError is refused as one, as by typed_failures.
    """

    with typed_failures(operation):
        initialize_nonfinite_flag(kernel_module, nonfinite_flag, phase)
        yield
        require_finite_or_defer(nonfinite_flag, phase, operation)


def complete_nonfinite_phase(
    phase: NonfinitePhase,
    operation: str,
) -> None:
    """Read one complete phase status before any engine result becomes observable."""

    _require_active_phase(phase)
    if not phase._started:
        _refuse_invalid_phase("nonfinite phase completed before device execution")
    phase._completed = True
    _read_and_require_finite(phase._flag, operation)


def _require_active_phase(phase: NonfinitePhase) -> None:
    if type(phase) is not NonfinitePhase:
        raise TypeError("phase must be an exact internal NonfinitePhase")
    if phase._completed:
        _refuse_invalid_phase("nonfinite phase was already completed")


def _require_phase_flag(phase: NonfinitePhase, nonfinite_flag: object) -> None:
    _require_active_phase(phase)
    if nonfinite_flag is not phase._flag:
        _refuse_invalid_phase("kernel status differs from its nonfinite phase")


def _read_and_require_finite(nonfinite_flag: object, operation: str) -> None:
    try:
        is_nonfinite = torch_backend.read_control_flag(nonfinite_flag) != 0
    except (RuntimeError, TypeError) as error:
        raise KernelError(
            KernelErrorCode.KERNEL_EXECUTION_FAILED,
            f"{operation} nonfinite status read failed: {error}",
        ) from error
    if is_nonfinite:
        raise KernelError(
            KernelErrorCode.NONFINITE,
            f"{operation} encountered a nonfinite input or result",
        )


def _refuse_invalid_phase(message: str) -> Never:
    raise KernelError(KernelErrorCode.KERNEL_EXECUTION_FAILED, message)
