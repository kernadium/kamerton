"""JAX-only explicit ordinary process storage binding; no CPU/provider fallback."""

import jax
import numpy as np

from kamerton_jax.data_type import TensorView

from . import jax_backend
from .execution_device import CPU_DEVICE, selected_execution_device


def create_device_anchor() -> TensorView:
    """Admit exactly the admitted route's physical device before any numerical execution.

    The route's admission selected the device class; this start-up check places the anchor on
    that class's device zero and refuses rather than fall back to any other device. On the CPU
    route it also refuses a process whose JAX started a non-CPU backend: the CPU route's
    selection limits JAX to its CPU platform, so only a backend started before admission can
    make another platform the default.
    """
    selected = selected_execution_device()
    devices = jax.devices(selected.platform)
    if not devices:
        raise RuntimeError(
            f"ordinary JAX execution requires the selected {selected.selection_name}"
        )
    if selected is CPU_DEVICE and jax.default_backend() != CPU_DEVICE.platform:
        raise RuntimeError("the JAX CPU route started a non-CPU backend before its admission")
    device = next((item for item in devices if item.id == 0), None)
    if device is None:
        raise RuntimeError(f"ordinary JAX execution requires {selected.selection_name} device zero")
    values = jax.device_put(np.empty((1,), dtype=np.float32), device=device)
    anchor = jax_backend.admit_host_array(values)
    if not jax_backend.is_route_device(anchor):
        raise RuntimeError(
            f"ordinary JAX execution requires physical {selected.storage_name} storage"
        )
    return anchor
