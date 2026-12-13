"""Host-only operand checks, launch geometry and device-module loading for every kernel boundary.

Each kernel names its own operation in the refusal messages these checks raise; the operation
modules keep their own dtype routes, allocations and device programs.
"""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Protocol

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import TensorView
from kamerton_triton.data_type.layout import MAXIMUM_UNSIGNED_64

from .cache import KernelExecutionScope
from .errors import KernelError, KernelErrorCode

DIRECT_EXECUTION = "direct_execution"
# Provenance measured_for_named_target: retained gfx1151 elementwise geometry in
# src/triton/kamerton_triton/engine.py. This graft makes no new performance claim.
POINTWISE_BLOCK_SIZE = 1024


class DirectExecutionResult:
    """A kernel result computed directly on its admitted views, with no materialization record."""

    __slots__ = ()

    @property
    def execution_disposition(self) -> str:
        return DIRECT_EXECUTION

    @property
    def materialization_record_count(self) -> int:
        return 0


class LaunchableKernel(Protocol):
    """One Triton JIT kernel: indexing it with a launch grid returns its launcher."""

    def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., object]: ...


def require_scope(value: object) -> None:
    """Require the exact backend-free cache scope type."""

    if type(value) is not KernelExecutionScope:
        raise TypeError("scope must be an exact KernelExecutionScope")


def require_view(view: TensorView, role: str) -> None:
    """Reauthenticate one exact direct operand before any descriptor field is read.

    LAYOUT-001 operator precondition: the live binding is checked against its detached
    descriptor at every operator entry.
    """

    if type(view) is not TensorView:
        raise TypeError(f"{role} must be an exact admitted TensorView")
    torch_backend.reauthenticate_view(view)


def require_rank(view: TensorView, expected_rank: int, role: str) -> None:
    """Require one exact admitted view with the selected rank."""

    require_view(view, role)
    if view.descriptor.rank != expected_rank:
        raise KernelError(KernelErrorCode.RANK_MISMATCH, f"{role} has the wrong rank")


@dataclass(frozen=True, slots=True, kw_only=True)
class DeviceRefusals:
    """One kernel's refusal text for operands on different devices, and the device kind it
    names when no executable device is available."""

    mismatch: str
    device: str


def require_device_route(views: tuple[TensorView, ...], operation: str) -> None:
    """Require common executable device storage without framework autograd."""

    require_device_views(
        views,
        DeviceRefusals(mismatch=f"{operation} operands changed device", device="CUDA/ROCm device"),
    )


def require_device_views(views: tuple[TensorView, ...], refusals: DeviceRefusals) -> None:
    """Require one device for all views, no framework autograd and an executable GPU, in order."""

    if any(not torch_backend.same_device(views[0], view) for view in views[1:]):
        raise KernelError(KernelErrorCode.DEVICE_MISMATCH, refusals.mismatch)
    for view in views:
        if torch_backend.requires_grad(view):
            raise KernelError(
                KernelErrorCode.AUTOGRAD_TENSOR_UNSUPPORTED,
                "Triton engine tensors must not request framework autograd",
            )
        if not torch_backend.has_executable_gpu_device(view):
            raise KernelError(
                KernelErrorCode.GPU_DEVICE_UNAVAILABLE,
                f"no executable {refusals.device} is available; CPU fallback is forbidden",
            )


def require_extent(shape_dimensions: tuple[int, ...], operation: str) -> None:
    """Refuse result extents outside the governed unsigned-64 domain."""

    element_count = 1
    for dimension in shape_dimensions:
        if element_count > MAXIMUM_UNSIGNED_64 // dimension:
            raise KernelError(
                KernelErrorCode.EXTENT_OVERFLOW,
                f"{operation} output element count exceeds unsigned-64 extent",
            )
        element_count *= dimension


def load_device_module(import_module: Callable[[], object], failure: str) -> object:
    """Lazily import one project-owned device-IR module without weakening the import firewall.

    ``import_module`` performs the kernel's own ``importlib.import_module`` call with its literal
    module name, so the ARCH-001 import scanner can classify the edge; ``failure`` is the refusal
    text, naming the module, for a module that cannot load.
    """

    if importlib.util.find_spec("triton") is None:
        raise KernelError(
            KernelErrorCode.TRITON_RUNTIME_UNAVAILABLE,
            "the Triton runtime is unavailable and no substitute route is permitted",
        )
    try:
        return import_module()
    except (ImportError, OSError, RuntimeError) as error:
        raise KernelError(
            KernelErrorCode.TRITON_RUNTIME_UNAVAILABLE,
            f"{failure}: {error}",
        ) from error


def bind_layout_metadata(view: TensorView) -> object:
    """Bind one operand's shape and strides as read-only device index metadata."""

    descriptor = view.descriptor
    values = descriptor.shape_dimensions + descriptor.strides_elements
    return torch_backend.bind_index_metadata(view, values)


def require_fresh_outputs(
    inputs: tuple[TensorView, ...],
    outputs: tuple[TensorView, ...],
    operation: str,
) -> None:
    """Require pairwise-distinct output storage that aliases no borrowed input."""

    input_identities = {view.descriptor.storage_identity for view in inputs}
    output_identities = [view.descriptor.storage_identity for view in outputs]
    if len(set(output_identities)) != len(output_identities) or any(
        output_identity in input_identities for output_identity in output_identities
    ):
        raise KernelError(
            KernelErrorCode.OUTPUT_ALIASING,
            f"ordinary {operation} outputs must be fresh and mutually nonaliasing",
        )


@contextmanager
def typed_failures(operation: str) -> Iterator[None]:
    """Run one launch block so that any failure other than a KernelError is refused as one.

    A KernelError passes through unchanged; any other Exception becomes KERNEL_EXECUTION_FAILED
    with the original as its cause. BaseException is not caught.

    A StopIteration is refused with no cause; it stays only the refusal's __context__. contextlib
    treats a generator error whose cause is the StopIteration it threw in as PEP 479's wrapper and
    re-raises the StopIteration, which would then escape this boundary, and leave
    finite_checked_launch as a bare RuntimeError.
    """

    try:
        yield
    except KernelError:
        raise
    except Exception as error:
        cause = None if isinstance(error, StopIteration) else error
        raise KernelError(
            KernelErrorCode.KERNEL_EXECUTION_FAILED,
            f"Triton {operation} launch failed: {error}",
        ) from cause


def launch_grid(element_count: int) -> tuple[int, ...]:
    """Return the deterministic one-dimensional block grid."""

    return ((element_count + POINTWISE_BLOCK_SIZE - 1) // POINTWISE_BLOCK_SIZE,)
