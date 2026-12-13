"""JAX-local known-byte admission over actual host/device limits, never a reservation."""

import sys

from kamerton_python_shared.host_capacity import query_host_limit
from kamerton_python_shared.host_capacity import (
    require_host_capacity as require_shared_host_capacity,
)

from kamerton_jax.data_type import TensorView
from kamerton_jax.kernels.storage_port import tensor_storage_operations

_STORAGE = tensor_storage_operations()


def require_host_capacity(required: int, role: str) -> None:
    require_shared_host_capacity(required, role, query_host_limit)


def require_device_capacity(anchor: TensorView, required: int, role: str) -> None:
    if type(required) is not int or not 0 <= required <= sys.maxsize:
        raise ValueError(f"{role} aggregate byte extent is not representable")
    devices = _STORAGE.logical_array(anchor).devices()
    if len(devices) != 1:
        raise ValueError("materialization requires one actual JAX storage device")
    statistics = next(iter(devices)).memory_stats()
    if statistics is None:
        return  # No invented limit, free-memory observation or allocation guarantee.
    limit = statistics.get("bytes_limit")
    if type(limit) is int and limit > 0 and required > limit:
        raise MemoryError(
            f"{role} known-byte lower bound {required} exceeds device bytes_limit {limit}"
        )
