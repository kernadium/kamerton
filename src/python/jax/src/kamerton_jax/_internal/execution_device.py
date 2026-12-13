"""The physical device class an ordinary JAX process executes on, chosen by its admitted route.

An ordinary JAX process serves exactly one request. Admitting that request's route selects the
route's device class before anything is allocated, and every device check in the adapter, the
kernels and the engine compares a view's actual DLPack device with that selection. A GPU route
therefore never computes on the host CPU, the CPU route never computes on a GPU, and nothing
falls back to another device. Until a route is selected the ROCm GPU is the default, so every
caller that selects nothing keeps the existing ROCm-only checks, codes and messages unchanged.

Library use selects the same way: the engine's first operation on a configuration selects the
route that configuration names, and a configuration naming no route is refused, so a CPU-route
configuration never runs on the GPU default.

Selecting the CPU route also limits JAX to its CPU platform before any backend initializes.
Otherwise the first device query would start every installed backend: on this machine the ROCm
runtime would open the GPU and XLA would preallocate GPU memory, which here is shared system
memory, for a process that never uses it. JAX still loads its installed ROCm PJRT plugin
library into the process; with the platform limited to the CPU it creates no GPU client.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
from kamerton_python_shared.route_selection import (
    OneRequestRouteSelection,
    RouteIdentity,
    RouteNamingExecution,
)


@dataclass(frozen=True, slots=True)
class ExecutionDevice:
    """One device class a JAX route executes on, with the words and codes its refusals use."""

    # JAX platform queried for the route's device zero.
    platform: str
    # DLPack device type name that every executed view of the route must report.
    dlpack_device_kind: str
    # Storage word in refusals, as in "requires an executed ROCm device".
    storage_name: str
    # Plan word in refusals, as in "differs from its GPU plan".
    plan_name: str
    # Selection words in refusals, as in "requires the selected HIP GPU".
    selection_name: str
    # Stable refusal values, shared by the kernel and data-type error enumerations.
    required_code: str
    # Stable refusal value, shared by the engine's graph and initialization enumerations.
    unavailable_code: str


ROCM_DEVICE = ExecutionDevice(
    platform="gpu",
    dlpack_device_kind="kDLROCM",
    storage_name="ROCm",
    plan_name="GPU",
    selection_name="HIP GPU",
    required_code="rocm_device_required",
    unavailable_code="gpu_device_unavailable",
)
CPU_DEVICE = ExecutionDevice(
    platform="cpu",
    dlpack_device_kind="kDLCPU",
    storage_name="CPU",
    plan_name="CPU",
    selection_name="CPU",
    required_code="cpu_device_required",
    unavailable_code="cpu_device_unavailable",
)


JAX_GPU_ROUTE: RouteIdentity = ("python_jax", "gpu_jax", "project_owned_jax", "gpu", "hip_gpu0")
JAX_CPU_ROUTE: RouteIdentity = ("python_jax", "cpu_jax", "project_owned_jax", "cpu", "cpu")
# The engine's route table: every admitted route identity and the device class it executes on.
# One shared model code runs on both; a route never substitutes the other's device.
JAX_ROUTES: dict[RouteIdentity, ExecutionDevice] = {
    JAX_GPU_ROUTE: ROCM_DEVICE,
    JAX_CPU_ROUTE: CPU_DEVICE,
}
# The pinned JAX leaves Config.update untyped; this typed name is the adapter's one call site.
_update_jax_configuration: Callable[[str, str], None] = jax.config.update


def _limit_platforms(device: ExecutionDevice) -> None:
    """Limit the CPU route's JAX to its CPU platform; only backends started later honour it."""
    if device is CPU_DEVICE:
        _update_jax_configuration("jax_platforms", CPU_DEVICE.platform)


_SELECTION = OneRequestRouteSelection(
    "JAX execution device", JAX_ROUTES, ROCM_DEVICE, _limit_platforms
)


def select_execution_device(device: ExecutionDevice) -> None:
    """Select the admitted route's device class before this process initializes any backend.

    The process serves one request, so it selects one device class: selecting the same class
    again changes nothing, and a different second selection is refused.
    """
    _SELECTION.select(device)


def select_configured_device(execution: RouteNamingExecution) -> ExecutionDevice:
    """Select the device class of the route an execution names; any other execution is refused."""
    return _SELECTION.select_route_of(execution)


def selected_execution_device() -> ExecutionDevice:
    """Return the device class every executed view of this process must inhabit."""
    return _SELECTION.selected()


__all__ = [
    "CPU_DEVICE",
    "JAX_CPU_ROUTE",
    "JAX_GPU_ROUTE",
    "JAX_ROUTES",
    "ROCM_DEVICE",
    "ExecutionDevice",
    "select_configured_device",
    "select_execution_device",
    "selected_execution_device",
]
