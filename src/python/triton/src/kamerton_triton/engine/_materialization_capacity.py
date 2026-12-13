"""Known-byte capacity preflight; runtime limits are neither free memory nor reservations."""

import sys
from collections.abc import Callable
from typing import cast

from kamerton_python_shared.data_type.storage import parameter_plan_extent
from kamerton_python_shared.host_capacity import MaterializationLimit, query_host_limit
from kamerton_python_shared.initialization.values import HostParameter

from kamerton_triton.configuration import ModelConfiguration, plan_parameter_shapes
from kamerton_triton.data_type import ElementDataType, TensorView

from ._owned_tensor import EngineDevice
from .errors import MaterializationCapacityError

__all__ = [
    "MaterializationLimit",
    "device_capacity",
    "known_host_parameter_bytes",
    "query_host_limit",
    "require_host_parameter_capacity",
    "require_known_capacity",
    "require_parameter_capacity",
    "require_prediction_capacity",
]

# Linux procfs row layouts, not new model/materialization admission ceilings.
_DEVICE_CAPACITY_FIELD_COUNT = 2  # native total bytes,integrated/shared-host flag


def known_host_parameter_bytes(model: ModelConfiguration, anchor: TensorView) -> int:
    """Fixed role prototypes only; sys.getsizeof is explicitly SHALLOW.

    Retained host FP32 bytes, host parameter/descriptor/name/shape objects and
    byte headers, native TensorView objects and known backing reference slots
    are counted. Backend storage, transitive graphs and allocator overhead are
    not fabricated; a separate device-domain check owns device storage.
    """
    plan = plan_parameter_shapes(model)
    pointer_slot = sys.getsizeof((None,)) - sys.getsizeof(())

    def known_record(index: int) -> int:
        descriptor = plan[index]
        return (
            descriptor.shape.checked_element_count * 4
            + sys.getsizeof(HostParameter(descriptor, b""))
            + sys.getsizeof(descriptor)
            + sys.getsizeof(descriptor.name)
            + sys.getsizeof(descriptor.name.canonical_name)
            + sys.getsizeof(descriptor.shape)
            + sys.getsizeof(descriptor.shape.dimensions)
            + sys.getsizeof(b"")
            + sys.getsizeof(anchor)
            # Host tuple, device-view tuple and registry entry tuple coexist.
            + 3 * pointer_slot
        )

    terminal = 1 + 4 * model.block_count
    known = known_record(0) + known_record(terminal) + known_record(terminal + 1)
    if model.output_bias:
        known += known_record(terminal + 2)
    block = sum(known_record(index) for index in (1, 2, 3, 4))
    return known + model.block_count * block


def require_known_capacity(required: int, limit: MaterializationLimit | None, role: str) -> None:
    """Refuse an ascertainable lower bound, never claim an allocator reservation."""
    if limit is not None and required > limit.byte_count:
        raise MaterializationCapacityError(
            f"{role} materialization known-byte lower bound {required} exceeds "
            f"limit {limit.byte_count} from {limit.source}",
        )


def device_capacity(device: EngineDevice) -> tuple[MaterializationLimit, bool] | None:
    # A missing optional runtime query is UNKNOWN, never a capability refusal.
    query = getattr(device.operations, "materialization_device_capacity", None)
    if not callable(query):
        return None
    try:
        value = cast(Callable[[TensorView], tuple[int, bool] | None], query)(device.anchor)
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return None
    if value is None or type(value) is not tuple or len(value) != _DEVICE_CAPACITY_FIELD_COUNT:
        return None
    count, integrated = value
    if type(count) is not int or count <= 0 or type(integrated) is not bool:
        return None
    return MaterializationLimit(count, "runtime_query:Torch.device.total_memory"), integrated


def require_host_parameter_capacity(
    model: ModelConfiguration,
    anchor: TensorView,
    device_info: tuple[MaterializationLimit, bool] | None = None,
) -> None:
    limit = query_host_limit()
    if limit is None and device_info is None:
        return  # Unknown query preserves the existing typed allocator backstop.
    required = known_host_parameter_bytes(model, anchor) if limit is not None else 0
    if device_info is not None:
        device_limit, integrated = device_info
        payload = parameter_plan_extent(model)[1]
        if integrated:
            required += payload  # Distinct host-source and device-master allocations, one domain.
        else:
            require_known_capacity(payload, device_limit, "parameter device")
    require_known_capacity(required, limit, "parameter")


def require_parameter_capacity(model: ModelConfiguration, device: EngineDevice) -> None:
    require_host_parameter_capacity(model, device.anchor, device_capacity(device))


def require_prediction_capacity(
    model: ModelConfiguration, device: EngineDevice, compute_dtype: ElementDataType
) -> None:
    """One immutable-owner materialization check, never inside predict's step loop."""
    host_limit = query_host_limit()
    information = device_capacity(device)
    if host_limit is None and information is None:
        return
    count, masters = parameter_plan_extent(model)
    separate_compute = compute_dtype is ElementDataType.BF16
    device_bytes = masters + (masters // 4 * compute_dtype.byte_count if separate_compute else 0)
    # Actual TensorView objects are shallow-counted; no Torch/GC object graph is invented.
    host_bytes = count * sys.getsizeof(device.anchor) * (2 if separate_compute else 1)
    if information is not None:
        device_limit, integrated = information
        if integrated:
            host_bytes += device_bytes
        else:
            require_known_capacity(device_bytes, device_limit, "resident prediction device")
    require_known_capacity(host_bytes, host_limit, "resident prediction host")
