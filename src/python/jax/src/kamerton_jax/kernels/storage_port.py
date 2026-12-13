"""Native storage operations used to compose project-owned JAX kernels.

The kernel boundary owns this narrow interface. The existing adapter retains
all allocation, DLPack authentication and transfer mechanics; engines borrow
these operations rather than depending on the adapter implementation. No
registry, cache admission, graph choice or numerical policy lives in this port.
"""

from typing import Protocol

import jax
from kamerton_python_shared.route_selection import RouteNamingExecution

from kamerton_jax._internal import execution_device, jax_backend
from kamerton_jax._internal.execution_device import ExecutionDevice
from kamerton_jax.data_type import NormalizedLayoutTransform, TensorView


class TensorStorageOperations(Protocol):
    """Exact native binding surface required by kernel-result orchestration."""

    def reauthenticate_view(self, view: TensorView) -> None: ...

    def logical_array(self, view: TensorView) -> jax.Array: ...

    def same_device(self, left: TensorView, right: TensorView) -> bool: ...

    def is_route_device(self, view: TensorView) -> bool: ...

    def selected_execution_device(self) -> ExecutionDevice: ...

    def admit_array(self, array: object, transform: NormalizedLayoutTransform) -> TensorView: ...

    def admit_host_array_on_device(
        self, values: object, device_anchor: TensorView
    ) -> TensorView: ...

    def transpose_rank_two(self, view: TensorView) -> TensorView: ...

    def copy_to_host(self, view: TensorView) -> object: ...

    def fresh_device_copy(self, array: object) -> jax.Array: ...


def tensor_storage_operations() -> TensorStorageOperations:
    """Borrow the existing native implementation, with no alternative constructor."""
    return jax_backend


def select_configured_device(execution: RouteNamingExecution) -> ExecutionDevice:
    """Select the device class of the route a configuration names; any other route is refused.

    Engine operations call this as a configuration enters, so library use honours the
    configured route exactly as an admitted ordinary request does.
    """
    return execution_device.select_configured_device(execution)
