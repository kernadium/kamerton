"""Engine-local authentication for fresh finite JAX publications."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import final

import jax
import jax.numpy as jnp
from kamerton_python_shared.data_type.storage import borrowed_storage_identities

from kamerton_jax.data_type import (
    ElementDataType,
    StorageIdentity,
    TensorView,
    TensorViewClass,
)
from kamerton_jax.kernels.compilation_port import compile_program
from kamerton_jax.kernels.storage_port import tensor_storage_operations

_STORAGE_OPERATIONS = tensor_storage_operations()


class OwnedTensorAuthenticationError(ValueError):
    """A candidate result tensor failed complete publication authentication."""


def _finite(array: jax.Array) -> jax.Array:
    return jnp.all(jnp.isfinite(array))


_execute_finite = compile_program(_finite)


def _check_output_finite(view: TensorView) -> bool:
    finite = _execute_finite(_STORAGE_OPERATIONS.logical_array(view))
    return bool(jax.device_get(finite))


def _finite_outputs(arrays: tuple[jax.Array, ...]) -> jax.Array:
    return jnp.stack(tuple(_finite(array) for array in arrays))


_execute_finite_outputs = compile_program(_finite_outputs)


@final
class BatchOutputFiniteStatus:
    """Read one status vector, while preserving each publication role's own refusal."""

    def __init__(self, views: tuple[TensorView, ...]) -> None:
        self._views = views
        self._status_by_view: dict[TensorView, bool] | None = None

    def check(self, view: TensorView) -> bool:
        if self._status_by_view is None:
            device = _STORAGE_OPERATIONS.logical_array(view).device
            # A foreign-device candidate is refused at its own metadata check, not by this jit.
            arrays = {
                item: array
                for item in self._views
                if (array := _STORAGE_OPERATIONS.logical_array(item)).device == device
            }
            # Check the copies, not the producer's attestation; device_get waits for this vector.
            flags = jax.device_get(_execute_finite_outputs(tuple(arrays.values())))
            self._status_by_view = dict(zip(arrays, (bool(flag) for flag in flags), strict=True))
        if view not in self._status_by_view:
            raise OwnedTensorAuthenticationError("output is not in its finite status batch")
        return self._status_by_view[view]


@dataclass(frozen=True, slots=True)
class OutputAuthentication:
    """Check output storage against the transaction's device, owners, and finite status."""

    device_anchor: TensorView
    occupied_identities: set[StorageIdentity]
    batch_finite_status: BatchOutputFiniteStatus | None = None

    def check_finite(self, view: TensorView) -> bool:
        if self.batch_finite_status is None:
            return _check_output_finite(view)
        return self.batch_finite_status.check(view)


def storage_identities(views: tuple[TensorView, ...]) -> set[StorageIdentity]:
    return borrowed_storage_identities(
        views,
        TensorView,
        _STORAGE_OPERATIONS.reauthenticate_view,
        lambda view: view.descriptor.storage_identity,
        OwnedTensorAuthenticationError,
    )


def validate_fresh_output(
    view: TensorView,
    expected: tuple[tuple[int, ...], ElementDataType],
    authentication: OutputAuthentication,
    role: str,
) -> None:
    """Admit one finite, canonical, fresh, nonaliasing result on the route's device."""

    if type(view) is not TensorView:
        raise OwnedTensorAuthenticationError(f"{role} is not an exact TensorView")
    _STORAGE_OPERATIONS.reauthenticate_view(view)
    descriptor = view.descriptor
    shape, element_dtype = expected
    if (
        descriptor.shape_dimensions != shape
        or descriptor.storage_extent_elements != math.prod(shape)
        or descriptor.element_dtype is not element_dtype
        or descriptor.view_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        or not _STORAGE_OPERATIONS.is_route_device(view)
        or not _STORAGE_OPERATIONS.same_device(authentication.device_anchor, view)
    ):
        device = _STORAGE_OPERATIONS.selected_execution_device()
        raise OwnedTensorAuthenticationError(
            f"{role} differs from its declared {device.storage_name} result"
        )
    identity = descriptor.storage_identity
    if identity in authentication.occupied_identities:
        raise OwnedTensorAuthenticationError(f"{role} does not own fresh storage")
    if not authentication.check_finite(view):
        raise OwnedTensorAuthenticationError(f"{role} contains a nonfinite value")
    authentication.occupied_identities.add(identity)


def validate_fresh_fp32_output(
    view: TensorView,
    shape: tuple[int, ...],
    authentication: OutputAuthentication,
    role: str,
) -> None:
    """Admit one finite, canonical, fresh, nonaliasing fp32 result."""

    validate_fresh_output(
        view,
        (shape, ElementDataType.FP32),
        authentication,
        role,
    )
