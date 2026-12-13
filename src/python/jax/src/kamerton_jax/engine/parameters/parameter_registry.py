"""Engine-owned JAX parameter entries and their canonical byte identity."""

from __future__ import annotations

import re
from collections.abc import Mapping
from functools import partial
from types import MappingProxyType
from typing import ClassVar, Never, final

from kamerton_canonical.configuration import (
    ParameterName,
    ParameterShapeDescriptor,
    ParameterShapePlan,
)
from kamerton_python_shared.data_type.storage import parameter_storage_matches, retain_fresh_storage
from kamerton_python_shared.parameters.registry_storage import (
    ParameterRegistryEntries,
    ParameterRegistryValue,
    build_parameter_entries,
    require_exact_registry_plan,
)

from kamerton_jax.data_type import ElementDataType, TensorView, TensorViewClass, TensorViewError
from kamerton_jax.kernels.storage_port import tensor_storage_operations

from ..errors import ParameterInitializationError, ParameterInitializationErrorCode

_STORAGE_OPERATIONS = tensor_storage_operations()

_LOWER_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)
_CONSTRUCTION_TOKEN = object()


class ParameterRegistryAuthenticationError(ValueError):
    """A claimed registry no longer matches its configuration-owned JAX plan."""


class ParameterGenerationAuthenticationError(ParameterRegistryAuthenticationError):
    """A published registry's transaction generation no longer matches its retained receipt."""


@final
class ParameterRegistryEntry(
    ParameterRegistryValue[ParameterShapeDescriptor, TensorView, ParameterName]
):
    """One configuration descriptor bound to fresh engine-owned storage on the route's device."""

    __slots__ = ("_descriptor", "_tensor_view")
    _immutability_message: ClassVar[str] = "ParameterRegistryEntry is immutable"

    _accept_construction_token = staticmethod(lambda token: token is _CONSTRUCTION_TOKEN)
    _construction_message = "parameter entries are created only by engine initialization"


@final
class ParameterRegistry(ParameterRegistryEntries[ParameterRegistryEntry, ParameterName]):
    """One complete ordered JAX-device parameter generation."""

    __slots__ = ("_entries", "_entry_indices", "_generation_receipt", "_parameter_generation_id")
    _immutability_message: ClassVar[str] = "ParameterRegistry is immutable"
    _entry_indices: Mapping[str, int]
    _generation_receipt: str

    _accept_construction_token = staticmethod(lambda token: token is _CONSTRUCTION_TOKEN)
    _construction_message = "parameter registries are created only by engine initialization"

    def __init__(
        self,
        entries: tuple[ParameterRegistryEntry, ...],
        parameter_generation_id: str,
        construction_token: object,
    ) -> None:
        self._retain_parameter_fields(entries, parameter_generation_id, construction_token)
        object.__setattr__(self, "_generation_receipt", parameter_generation_id)

    @classmethod
    def _create(
        cls,
        plan: ParameterShapePlan,
        tensor_views: tuple[TensorView, ...],
        parameter_generation_id: str,
        device_anchor: TensorView,
    ) -> ParameterRegistry:
        """Validate one complete private candidate before publication."""

        _validate_registry_candidate(plan, tensor_views, parameter_generation_id, device_anchor)
        entries = build_parameter_entries(
            plan,
            tensor_views,
            partial(ParameterRegistryEntry, construction_token=_CONSTRUCTION_TOKEN),
        )
        return cls(entries, parameter_generation_id, _CONSTRUCTION_TOKEN)

    _parse_name = staticmethod(ParameterName)


def _refuse(code: ParameterInitializationErrorCode, message: str) -> Never:
    raise ParameterInitializationError(code, message)


def _validate_registry_candidate(
    plan: ParameterShapePlan,
    tensor_views: tuple[TensorView, ...],
    parameter_generation_id: str,
    device_anchor: TensorView,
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
    try:
        _STORAGE_OPERATIONS.reauthenticate_view(device_anchor)
    except (TypeError, TensorViewError) as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.DEVICE_ANCHOR_AUTHENTICATION_FAILED,
            "device anchor changed before parameter registry publication",
        ) from error
    storage_identities: set[object] = {device_anchor.descriptor.storage_identity}
    for descriptor, tensor_view in zip(plan, tensor_views, strict=True):
        _validate_entry(descriptor, tensor_view, device_anchor, storage_identities)


def _validate_entry(
    descriptor: ParameterShapeDescriptor,
    tensor_view: TensorView,
    device_anchor: TensorView,
    storage_identities: set[object],
) -> None:
    try:
        _STORAGE_OPERATIONS.reauthenticate_view(tensor_view)
    except (TypeError, TensorViewError) as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.PLAN_MISMATCH,
            f"{descriptor.name.canonical_name} storage cannot be reauthenticated",
        ) from error
    actual = tensor_view.descriptor
    if (
        not parameter_storage_matches(
            actual,
            descriptor.shape,
            ElementDataType.FP32,
            TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR,
        )
        or not _STORAGE_OPERATIONS.same_device(device_anchor, tensor_view)
        or not _STORAGE_OPERATIONS.is_route_device(tensor_view)
    ):
        device_plan = _STORAGE_OPERATIONS.selected_execution_device().plan_name
        _refuse(
            ParameterInitializationErrorCode.PLAN_MISMATCH,
            f"{descriptor.name.canonical_name} storage differs from its {device_plan} plan",
        )
    retain_fresh_storage(
        actual.storage_identity,
        storage_identities,
        lambda: ParameterInitializationError(
            ParameterInitializationErrorCode.OUTPUT_ALIASING,
            f"{descriptor.name.canonical_name} does not own fresh storage",
        ),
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
        generation_id = object.__getattribute__(registry, "_parameter_generation_id")
        receipt = object.__getattribute__(registry, "_generation_receipt")
        if type(receipt) is not str or receipt != generation_id:
            raise ParameterGenerationAuthenticationError(
                "parameter registry generation differs from its published transaction receipt"
            )
        if (
            type(entries) is not tuple
            or not entries
            or type(generation_id) is not str
            or _LOWER_SHA256.fullmatch(generation_id) is None
            or len(entries) != len(plan)
        ):
            raise ParameterRegistryAuthenticationError(
                "parameter registry structure differs from the complete graph plan"
            )
        views = _reauthenticate_entries(entries, plan)
        expected_indices = {
            descriptor.name.canonical_name: index for index, descriptor in enumerate(plan)
        }
        indices = object.__getattribute__(registry, "_entry_indices")
        if type(indices) is not MappingProxyType or dict(indices) != expected_indices:
            raise ParameterRegistryAuthenticationError(
                "parameter registry index differs from the complete graph plan"
            )
        return views
    except ParameterRegistryAuthenticationError:
        raise
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        raise ParameterRegistryAuthenticationError(
            "parameter registry authentication failed"
        ) from error


def _reauthenticate_entries(
    entries: tuple[ParameterRegistryEntry, ...],
    plan: ParameterShapePlan,
) -> tuple[TensorView, ...]:
    views: list[TensorView] = []
    storage_identities: set[object] = set()
    reference: TensorView | None = None
    for expected, entry in zip(plan, entries, strict=True):
        if type(entry) is not ParameterRegistryEntry or entry.descriptor != expected:
            raise ParameterRegistryAuthenticationError(
                "parameter registry entry differs from its graph descriptor"
            )
        view = entry.tensor_view
        _STORAGE_OPERATIONS.reauthenticate_view(view)
        actual = view.descriptor
        if not parameter_storage_matches(
            actual,
            expected.shape,
            ElementDataType.FP32,
            TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR,
        ) or not _STORAGE_OPERATIONS.is_route_device(view):
            device_plan = _STORAGE_OPERATIONS.selected_execution_device().plan_name
            raise ParameterRegistryAuthenticationError(
                f"{expected.name.canonical_name} no longer matches its {device_plan} plan"
            )
        if reference is not None and not _STORAGE_OPERATIONS.same_device(reference, view):
            device_plan = _STORAGE_OPERATIONS.selected_execution_device().plan_name
            raise ParameterRegistryAuthenticationError(
                f"parameter registry entries no longer share one {device_plan} device"
            )
        reference = view if reference is None else reference
        if actual.storage_identity in storage_identities:
            raise ParameterRegistryAuthenticationError(
                "parameter registry entries no longer own distinct storage"
            )
        storage_identities.add(actual.storage_identity)
        views.append(view)
    return tuple(views)
