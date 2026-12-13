"""Engine-owned GPU parameter entries and their canonical byte identity."""

from __future__ import annotations

import re
from collections.abc import Mapping
from functools import partial
from types import MappingProxyType
from typing import ClassVar, Never, final

from kamerton_python_shared.data_type.storage import retain_fresh_storage
from kamerton_python_shared.parameters.registry_storage import (
    ParameterRegistryEntries,
    ParameterRegistryValue,
    build_parameter_entries,
    require_exact_registry_plan,
)

from kamerton_triton.configuration import (
    ParameterName,
    ParameterShapeDescriptor,
    ParameterShapePlan,
)
from kamerton_triton.data_type import ElementDataType, TensorView, TensorViewClass

from .._owned_tensor import EngineDevice, EngineDeviceOperations
from ..errors import ParameterInitializationError, ParameterInitializationErrorCode

_LOWER_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)
_CONSTRUCTION_TOKEN = object()


def _fresh_storage_error(descriptor: ParameterShapeDescriptor) -> ParameterInitializationError:
    return ParameterInitializationError(
        ParameterInitializationErrorCode.OUTPUT_ALIASING,
        f"{descriptor.name.canonical_name} does not own fresh storage",
    )


class ParameterRegistryAuthenticationError(ValueError):
    """A claimed registry no longer matches its configuration-owned GPU plan."""


@final
class ParameterRegistryEntry(
    ParameterRegistryValue[ParameterShapeDescriptor, TensorView, ParameterName]
):
    """One configuration descriptor bound to fresh engine-owned GPU storage."""

    __slots__ = ("_descriptor", "_tensor_view")
    _immutability_message: ClassVar[str] = "ParameterRegistryEntry is immutable"

    _accept_construction_token = staticmethod(lambda token: token is _CONSTRUCTION_TOKEN)
    _construction_message = "parameter entries are created only by engine initialization"


@final
class ParameterRegistry(ParameterRegistryEntries[ParameterRegistryEntry, ParameterName]):
    """One complete ordered GPU parameter generation."""

    __slots__ = ("_device_operations", "_entries", "_entry_indices", "_parameter_generation_id")
    _immutability_message: ClassVar[str] = "ParameterRegistry is immutable"
    _device_operations: EngineDeviceOperations
    _entry_indices: Mapping[str, int]

    _accept_construction_token = staticmethod(lambda token: token is _CONSTRUCTION_TOKEN)
    _construction_message = "parameter registries are created only by engine initialization"

    def __init__(
        self,
        entries: tuple[ParameterRegistryEntry, ...],
        parameter_generation_id: str,
        device_operations: EngineDeviceOperations,
        construction_token: object,
    ) -> None:
        self._retain_parameter_fields(entries, parameter_generation_id, construction_token)
        object.__setattr__(self, "_device_operations", device_operations)

    @classmethod
    def _create(
        cls,
        plan: ParameterShapePlan,
        tensor_views: tuple[TensorView, ...],
        parameter_generation_id: str,
        device: EngineDevice,
    ) -> ParameterRegistry:
        """Validate one complete private candidate before publication."""

        _validate_registry_candidate(plan, tensor_views, parameter_generation_id, device)
        entries = build_parameter_entries(
            plan,
            tensor_views,
            partial(ParameterRegistryEntry, construction_token=_CONSTRUCTION_TOKEN),
        )
        return cls(entries, parameter_generation_id, device.operations, _CONSTRUCTION_TOKEN)

    @property
    def device_operations(self) -> EngineDeviceOperations:
        """The operations of the backend adapter that admitted this generation's storage."""

        return self._device_operations

    _parse_name = staticmethod(ParameterName)


def _refuse(code: ParameterInitializationErrorCode, message: str) -> Never:
    raise ParameterInitializationError(code, message)


def _validate_registry_candidate(
    plan: ParameterShapePlan,
    tensor_views: tuple[TensorView, ...],
    parameter_generation_id: str,
    device: EngineDevice,
) -> None:
    if (
        type(plan) is not ParameterShapePlan
        or type(tensor_views) is not tuple
        or len(plan) != len(tensor_views)
    ):
        _refuse(
            ParameterInitializationErrorCode.PLAN_MISMATCH,
            "parameter entry count differs from the configuration-owned plan",
        )
    if (
        type(parameter_generation_id) is not str
        or _LOWER_SHA256.fullmatch(parameter_generation_id) is None
    ):
        _refuse(
            ParameterInitializationErrorCode.PLAN_MISMATCH,
            "parameter generation identity must be lowercase SHA-256",
        )
    if type(device) is not EngineDevice:
        raise TypeError("parameter registry publication requires an exact EngineDevice")
    device_anchor, operations = device.anchor, device.operations
    operations.reauthenticate_view(device_anchor)
    storage_identities = {device_anchor.descriptor.storage_identity}
    for descriptor, tensor_view in zip(plan, tensor_views, strict=True):
        operations.reauthenticate_view(tensor_view)
        actual = tensor_view.descriptor
        if (
            actual.shape_dimensions != descriptor.shape.dimensions
            or actual.storage_extent_elements != descriptor.shape.checked_element_count
            or actual.element_dtype is not ElementDataType.FP32
            or actual.view_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
            or operations.requires_grad(tensor_view)
            or not operations.same_device(device_anchor, tensor_view)
            or not operations.has_executable_gpu_device(tensor_view)
        ):
            _refuse(
                ParameterInitializationErrorCode.PLAN_MISMATCH,
                f"{descriptor.name.canonical_name} storage differs from its GPU plan",
            )
        retain_fresh_storage(
            actual.storage_identity,
            storage_identities,
            partial(_fresh_storage_error, descriptor),
        )


def reauthenticate_parameter_registry(
    registry: ParameterRegistry,
    plan: ParameterShapePlan,
) -> tuple[TensorView, ...]:
    """Authenticate one exact published registry before graph execution borrows it."""

    require_exact_registry_plan(
        registry,
        plan,
        (ParameterRegistry, ParameterShapePlan),
        ParameterRegistryAuthenticationError,
    )
    try:
        entries = object.__getattribute__(registry, "_entries")
        indices = object.__getattribute__(registry, "_entry_indices")
        generation_id = object.__getattribute__(registry, "_parameter_generation_id")
        operations = object.__getattribute__(registry, "_device_operations")
        expected_descriptors = tuple(plan)
        expected_indices = {
            descriptor.name.canonical_name: index
            for index, descriptor in enumerate(expected_descriptors)
        }
        if (
            type(entries) is not tuple
            or not entries
            or type(indices) is not MappingProxyType
            or dict(indices) != expected_indices
            or type(generation_id) is not str
            or _LOWER_SHA256.fullmatch(generation_id) is None
            or len(entries) != len(expected_descriptors)
        ):
            raise ParameterRegistryAuthenticationError(
                "parameter registry structure differs from the complete graph plan"
            )
        views: list[TensorView] = []
        storage_identities: set[object] = set()
        reference: TensorView | None = None
        for expected, entry in zip(expected_descriptors, entries, strict=True):
            if type(entry) is not ParameterRegistryEntry or entry.descriptor != expected:
                raise ParameterRegistryAuthenticationError(
                    "parameter registry entry differs from its graph descriptor"
                )
            view = entry.tensor_view
            operations.reauthenticate_view(view)
            actual = view.descriptor
            if (
                actual.shape_dimensions != expected.shape.dimensions
                or actual.storage_extent_elements != expected.shape.checked_element_count
                or actual.element_dtype is not ElementDataType.FP32
                or actual.view_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
                or operations.requires_grad(view)
                or not operations.has_executable_gpu_device(view)
            ):
                raise ParameterRegistryAuthenticationError(
                    f"{expected.name.canonical_name} no longer matches its GPU plan"
                )
            if reference is not None and not operations.same_device(reference, view):
                raise ParameterRegistryAuthenticationError(
                    "parameter registry entries no longer share one GPU device"
                )
            reference = view if reference is None else reference
            storage_identity = actual.storage_identity
            if storage_identity in storage_identities:
                raise ParameterRegistryAuthenticationError(
                    "parameter registry entries no longer own distinct storage"
                )
            storage_identities.add(storage_identity)
            views.append(view)
        return tuple(views)
    except ParameterRegistryAuthenticationError:
        raise
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        raise ParameterRegistryAuthenticationError(
            "parameter registry authentication failed"
        ) from error
