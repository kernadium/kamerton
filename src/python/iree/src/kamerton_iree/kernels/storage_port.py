"""Borrow authenticated native operations for kernel-owned device storage.

The actual adapter retains SDK/class/signature admission and upload behavior.
The engine consumes only these storage interfaces; graph, registry and cache
admission remain engine-owned. Each borrow reuses the process's one runtime
admission, without a replacement device/array implementation.
"""

from .._internal.iree_hal_api import (
    read_device_array_to_host,
    read_device_arrays_batched,
)
from .._internal.iree_runtime_api import metadata_runtime_api, runtime_api
from .native_ports import NativeMetadataModule, RuntimeArrayApi


def array_storage_operations() -> RuntimeArrayApi:
    """Borrow the genuine native class and explicit upload operation."""
    return runtime_api()


def array_metadata_operations() -> NativeMetadataModule:
    """Borrow genuine HAL dtype/storage metadata without opening a device."""
    return metadata_runtime_api()


__all__ = [
    "array_metadata_operations",
    "array_storage_operations",
    "read_device_array_to_host",
    "read_device_arrays_batched",
]
