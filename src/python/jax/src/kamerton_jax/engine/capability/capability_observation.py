"""Engine-owned exact selected-device target observation before capability advertisement."""

from dataclasses import dataclass
from typing import Protocol

import rfc8785

from kamerton_jax.data_type import TensorView
from kamerton_jax.kernels.storage_port import tensor_storage_operations

# The PROTOCOL-001 target-identity scheme of each JAX route: the
# GPU route reads its Device's compute_capability token (rules[0]); the CPU route reads its
# Device's platform, device_kind and id as one tuple (rules[10]).
JAX_COMPUTE_CAPABILITY_SCHEME = "jax_compute_capability"
JAX_CPU_DEVICE_TUPLE_SCHEME = "jax_cpu_device_tuple"
# The scheme each route's device is observed under, keyed by the device's JAX platform.
_ROUTE_SCHEMES = {"gpu": JAX_COMPUTE_CAPABILITY_SCHEME, "cpu": JAX_CPU_DEVICE_TUPLE_SCHEME}

_STORAGE_OPERATIONS = tensor_storage_operations()


class CapabilityTargetNotObservedError(RuntimeError):
    """The selected executable device did not expose its prescribed runtime identity."""


@dataclass(frozen=True, slots=True)
class CapabilityRuntimeDevice:
    """Unnormalized values read from the same selected JAX device as the anchor."""

    target_identity_value: str
    runtime_device_id: int
    storage_device_id: int
    runtime_device_kind: str
    # The scheme the value was observed under: the selected route's own scheme.
    target_identity_scheme: str


class CapabilityObservationOperations(Protocol):
    """Only the backend adapter reads device properties; the engine admits their joins."""

    def reauthenticate_view(self, anchor: TensorView) -> None: ...

    def is_executable_route_device(self, anchor: TensorView) -> bool: ...

    def observe_runtime_device(self, anchor: TensorView) -> CapabilityRuntimeDevice: ...


def jax_cpu_device_tuple(platform: str, device_kind: str, device_id: int) -> str:
    """Frame the rules[10] value: RFC 8785 array text of platform, device_kind and decimal id.

    The id's canonical decimal string and the array/string escaping are the scheme's only
    permitted framing; neither string is trimmed, case-folded or normalized.
    """
    return rfc8785.dumps([platform, device_kind, str(device_id)]).decode("utf-8")


def observe_capability_target(
    anchor: TensorView, operations: CapabilityObservationOperations
) -> CapabilityRuntimeDevice:
    """Authenticate the route's actual selected device and retain its exact raw identity.

    This does not advertise a dtype, instruction route, strict-scalar battery or roster.
    No target string can be inferred from device_kind, configuration or another provider.
    """
    if type(anchor) is not TensorView:
        raise ValueError("capability observation requires an exact TensorView anchor")
    selected = _STORAGE_OPERATIONS.selected_execution_device()
    operations.reauthenticate_view(anchor)
    if not operations.is_executable_route_device(anchor):
        raise CapabilityTargetNotObservedError(
            f"capabilities require the selected physical {selected.storage_name} device"
        )
    observed = operations.observe_runtime_device(anchor)
    require_capability_device(observed)
    if observed.target_identity_scheme != _ROUTE_SCHEMES[selected.platform]:
        raise CapabilityTargetNotObservedError(
            "the observed target identity scheme is not the selected route's scheme"
        )
    operations.reauthenticate_view(anchor)
    return observed


def require_capability_device(observed: CapabilityRuntimeDevice) -> None:
    """Validate the same exact native device fields at observation and DTO boundaries."""
    if type(observed) is not CapabilityRuntimeDevice:
        raise ValueError("capability device adapter returned a foreign observation")
    if observed.target_identity_scheme == JAX_CPU_DEVICE_TUPLE_SCHEME:
        _require_cpu_device_tuple(observed)
        return
    if observed.target_identity_scheme != JAX_COMPUTE_CAPABILITY_SCHEME:
        raise CapabilityTargetNotObservedError("JAX target identity scheme is not a route scheme")
    if (
        type(observed.target_identity_value) is not str
        or not observed.target_identity_value
        or any(character.isspace() for character in observed.target_identity_value)
        or type(observed.runtime_device_id) is not int
        or type(observed.storage_device_id) is not int
        or observed.runtime_device_id != 0
        or observed.storage_device_id != observed.runtime_device_id
    ):
        raise CapabilityTargetNotObservedError(
            "JAX compute_capability is absent or differs from hip_gpu0"
        )
    if type(observed.runtime_device_kind) is not str or not observed.runtime_device_kind:
        raise CapabilityTargetNotObservedError("the selected JAX runtime device kind is absent")


def _require_cpu_device_tuple(observed: CapabilityRuntimeDevice) -> None:
    """Admit only the CPU route's device zero, with its tuple framed exactly once.

    The platform must be cpu and the id must be the CPU route's device zero; the tuple's
    device_kind is the one read from that same Device, so a tuple crossed from another device,
    reframed or carrying a different kind does not equal the expected text and is refused.
    """
    kind = observed.runtime_device_kind
    if (
        type(kind) is not str
        or not kind
        or type(observed.runtime_device_id) is not int
        or type(observed.storage_device_id) is not int
        or observed.runtime_device_id != 0
        or observed.storage_device_id != observed.runtime_device_id
        or observed.target_identity_value != jax_cpu_device_tuple("cpu", kind, 0)
    ):
        raise CapabilityTargetNotObservedError(
            "JAX CPU device tuple is absent or differs from the CPU route's device zero"
        )
