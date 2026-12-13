"""Engine-local authentication for borrowed epochs and typed fresh publications."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

from kamerton_python_shared.data_type.storage import borrowed_storage_identities

from kamerton_triton.data_type import (
    ElementDataType,
    StorageIdentity,
    TensorView,
    TensorViewClass,
)
from kamerton_triton.kernels._finite_scan import contains_nonfinite_float


class EngineDeviceOperations(Protocol):
    """Device operations the engine borrows from the backend adapter that admitted its views.

    ARCH-001 keeps engine -> backend_adapter illegal, so the runner, the composition root,
    supplies the backend's implementation of this engine-owned port.
    """

    def reauthenticate_view(self, view: TensorView) -> None:
        """Recheck one borrowed binding before descriptor-derived device addressing."""
        ...

    def mutation_version(self, view: TensorView) -> int:
        """Return the shared in-place mutation epoch of one borrowed binding."""
        ...

    def requires_grad(self, view: TensorView) -> bool:
        """Return the framework autograd request bit of one admitted view."""
        ...

    def same_device(self, left: TensorView, right: TensorView) -> bool:
        """Return whether both bindings inhabit the same exact device."""
        ...

    def has_executable_gpu_device(self, view: TensorView) -> bool:
        """Return whether the binding has an executable GPU device."""
        ...

    def iter_tensor_payload_bits(self, view: TensorView) -> Iterator[int]:
        """Reauthenticate storage, then read exact logical payload bits without mutation."""
        ...

    def admit_contiguous_tensor(self, tensor: object) -> TensorView:
        """Admit one fresh canonical result with identity-transform provenance."""
        ...

    def transpose_rank_two(self, view: TensorView) -> TensorView:
        """Borrow one rank-two logical transpose with exact layout provenance."""
        ...

    def bind_fp32_scalar(self, view: TensorView, value: float) -> object:
        """Bind one validated binary32 scalar on the view's device and current stream."""
        ...

    def bind_fp32_payload_bytes(
        self, reference: TensorView, shape_dimensions: tuple[int, ...], payload_bytes: bytes
    ) -> object:
        """Copy one privately materialized fp32 payload into fresh device storage."""
        ...


@dataclass(frozen=True, slots=True)
class EngineDevice:
    """One admitted device anchor and the operations of the backend adapter that admitted it."""

    anchor: TensorView
    operations: EngineDeviceOperations


class OwnedTensorAuthenticationError(ValueError):
    """A candidate result tensor failed complete publication authentication."""


class BorrowedTensorMutationError(RuntimeError):
    """A borrowed graph operand changed during one backward transaction."""


@dataclass(frozen=True, slots=True)
class BorrowedTensorEpoch:
    """Exact borrowed bindings, their mutation versions, and the operations that read them."""

    views: tuple[TensorView, ...]
    versions: tuple[int, ...]
    operations: EngineDeviceOperations

    @classmethod
    def capture(
        cls, views: tuple[TensorView, ...], operations: EngineDeviceOperations
    ) -> BorrowedTensorEpoch:
        if type(views) is not tuple or any(type(view) is not TensorView for view in views):
            raise BorrowedTensorMutationError("borrowed epoch requires exact TensorViews")
        for view in views:
            operations.reauthenticate_view(view)
        versions = tuple(operations.mutation_version(view) for view in views)
        return cls(views, versions, operations)

    def require_unchanged(self) -> None:
        try:
            for view in self.views:
                self.operations.reauthenticate_view(view)
            observed = tuple(self.operations.mutation_version(view) for view in self.views)
        except (AttributeError, RuntimeError, TypeError, ValueError) as error:
            raise BorrowedTensorMutationError(
                "borrowed graph storage changed during backward"
            ) from error
        if observed != self.versions:
            raise BorrowedTensorMutationError("borrowed graph values mutated during backward")


def storage_identities(
    views: tuple[TensorView, ...], operations: EngineDeviceOperations
) -> set[StorageIdentity]:
    return borrowed_storage_identities(
        views,
        TensorView,
        operations.reauthenticate_view,
        lambda view: view.descriptor.storage_identity,
        OwnedTensorAuthenticationError,
    )


def _element_count(shape: tuple[int, ...]) -> int:
    count = 1
    for dimension in shape:
        count *= dimension
    return count


def validate_fresh_fp32_output(
    view: TensorView,
    shape: tuple[int, ...],
    device: EngineDevice,
    occupied_identities: set[StorageIdentity],
    role: str,
) -> None:
    """Require a fresh FP32 parameter gradient or scalar-loss publication."""

    validate_fresh_compute_output(
        view, (shape, ElementDataType.FP32), device, occupied_identities, role
    )


def validate_fresh_compute_output(
    view: TensorView,
    expected: tuple[tuple[int, ...], ElementDataType],
    device: EngineDevice,
    occupied_identities: set[StorageIdentity],
    role: str,
) -> None:
    """Admit one canonical, fresh, nonaliasing GPU result into a transaction."""

    shape, dtype = expected
    if dtype not in (ElementDataType.FP32, ElementDataType.BF16):
        raise OwnedTensorAuthenticationError(f"{role} has an unsupported floating dtype")
    if type(view) is not TensorView:
        raise OwnedTensorAuthenticationError(f"{role} is not an exact TensorView")
    operations = device.operations
    operations.reauthenticate_view(view)
    descriptor = view.descriptor
    if (
        descriptor.shape_dimensions != shape
        or descriptor.storage_extent_elements != _element_count(shape)
        or descriptor.element_dtype is not dtype
        or descriptor.view_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        or operations.requires_grad(view)
        or not operations.has_executable_gpu_device(view)
        or not operations.same_device(device.anchor, view)
    ):
        raise OwnedTensorAuthenticationError(f"{role} differs from its declared GPU result")
    identity = descriptor.storage_identity
    if identity in occupied_identities:
        raise OwnedTensorAuthenticationError(f"{role} does not own fresh storage")
    occupied_identities.add(identity)


def validate_finite_outputs(views: tuple[TensorView, ...], role: str) -> None:
    """Require one complete publication candidate set to pass a device aggregate scan."""

    try:
        nonfinite = contains_nonfinite_float(views)
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        raise OwnedTensorAuthenticationError(f"{role} finite scan failed") from error
    if nonfinite:
        raise OwnedTensorAuthenticationError(f"{role} contains a nonfinite floating value")
