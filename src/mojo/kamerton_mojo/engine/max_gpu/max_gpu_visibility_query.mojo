"""Backend-owned explicit HIP enumeration; no runner admission or context creation."""

from max.gpu.host import DeviceContext
from kamerton_mojo.engine.max_gpu.max_gpu_capability_query import (
    apply_default_max_gpu_memory_manager_policy,
)


def query_max_visible_device_count() raises -> Int:
    apply_default_max_gpu_memory_manager_policy()
    return DeviceContext.number_of_devices(api="hip")
