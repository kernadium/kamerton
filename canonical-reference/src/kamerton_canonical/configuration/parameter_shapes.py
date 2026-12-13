"""Lazy configuration-owned parameter-shape planning for GRAPH-001."""

from __future__ import annotations

import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import ClassVar, Final, Literal, Never, SupportsIndex, final, overload

from .errors import ModelConfigurationError
from .model import ModelConfiguration, _revalidate_model_configuration
from .parameter_name import ParameterName, _parameter_name_components
from .tensor_shape import TensorShape

type ParameterKind = Literal["matrix_weight", "normalization_scale", "bias"]
type GraphParameterRole = Literal[
    "input_projection_weight",
    "block_normalization_scale",
    "block_up_projection_weight",
    "block_gate_projection_weight",
    "block_down_projection_weight",
    "final_normalization_scale",
    "output_projection_weight",
    "output_projection_bias",
]

_DESCRIPTORS_PER_BLOCK: Final = 4
_CONSTRUCTION_TOKEN: Final = object()
_PARAMETER_KINDS: Final = frozenset({"bias", "matrix_weight", "normalization_scale"})
_GRAPH_PARAMETER_ROLES: Final = frozenset(
    {
        "block_down_projection_weight",
        "block_gate_projection_weight",
        "block_normalization_scale",
        "block_up_projection_weight",
        "final_normalization_scale",
        "input_projection_weight",
        "output_projection_bias",
        "output_projection_weight",
    }
)
_NAME_COMPONENT_CONTRACT: Final = {
    "down_projection.weight": ("matrix_weight", "block_down_projection_weight"),
    "final_normalization.normalization_scale": (
        "normalization_scale",
        "final_normalization_scale",
    ),
    "gate_projection.weight": ("matrix_weight", "block_gate_projection_weight"),
    "input_projection.weight": ("matrix_weight", "input_projection_weight"),
    "normalization_scale": ("normalization_scale", "block_normalization_scale"),
    "output_projection.bias": ("bias", "output_projection_bias"),
    "output_projection.weight": ("matrix_weight", "output_projection_weight"),
    "up_projection.weight": ("matrix_weight", "block_up_projection_weight"),
}
_ROLE_RANKS: Final = {
    "block_down_projection_weight": 2,
    "block_gate_projection_weight": 2,
    "block_normalization_scale": 1,
    "block_up_projection_weight": 2,
    "final_normalization_scale": 1,
    "input_projection_weight": 2,
    "output_projection_bias": 1,
    "output_projection_weight": 2,
}


def _is_exact_closed_string(value: object, allowed_values: frozenset[str]) -> bool:
    return type(value) is str and value in allowed_values


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ParameterShapeDescriptor:
    """Carry one exact five-field GRAPH-001 parameter-shape descriptor."""

    name: ParameterName
    shape: TensorShape
    kind: ParameterKind
    graph_role: GraphParameterRole
    block_ordinal: int | None

    def __post_init__(self) -> None:
        if type(self.name) is not ParameterName:
            raise ModelConfigurationError("descriptor name must be an exact ParameterName")
        if type(self.shape) is not TensorShape:
            raise ModelConfigurationError("descriptor shape must be an exact TensorShape")
        if not _is_exact_closed_string(self.kind, _PARAMETER_KINDS):
            raise ModelConfigurationError(
                "descriptor kind is outside the closed GRAPH-001 registry"
            )
        if not _is_exact_closed_string(self.graph_role, _GRAPH_PARAMETER_ROLES):
            raise ModelConfigurationError(
                "descriptor graph_role is outside the closed GRAPH-001 registry"
            )
        _validate_descriptor_relationships(self)


def _validate_descriptor_relationships(descriptor: ParameterShapeDescriptor) -> None:
    components = _parameter_name_components(descriptor.name.canonical_name)
    if components is None:
        raise ModelConfigurationError("descriptor name is outside the GRAPH-001 name grammar")
    name_component, name_block_ordinal = components
    expected_kind, expected_role = _NAME_COMPONENT_CONTRACT[name_component]
    if descriptor.kind != expected_kind or descriptor.graph_role != expected_role:
        raise ModelConfigurationError("descriptor name, kind, and graph_role are inconsistent")
    if name_block_ordinal is None:
        if descriptor.block_ordinal is not None:
            raise ModelConfigurationError("fixed descriptor block_ordinal must be absent")
    elif (
        type(descriptor.block_ordinal) is not int or descriptor.block_ordinal != name_block_ordinal
    ):
        raise ModelConfigurationError(
            "block descriptor block_ordinal must equal its eight-digit name ordinal"
        )
    if descriptor.shape.rank != _ROLE_RANKS[descriptor.graph_role]:
        raise ModelConfigurationError("descriptor shape rank is inconsistent with graph_role")


def _descriptor(
    *,
    canonical_name: str,
    dimensions: tuple[int, ...],
    kind: ParameterKind,
    graph_role: GraphParameterRole,
    block_ordinal: int | None,
) -> ParameterShapeDescriptor:
    return ParameterShapeDescriptor(
        name=ParameterName(canonical_name),
        shape=TensorShape(dimensions),
        kind=kind,
        graph_role=graph_role,
        block_ordinal=block_ordinal,
    )


class _IndexedParameterSequence(Sequence[ParameterShapeDescriptor]):
    """Shared non-persisted random-access and lazy-slicing behavior for parameter plans."""

    __slots__ = ()
    _non_persisted_message: ClassVar[str]

    def _sequence_snapshot(self) -> tuple[ParameterShapePlan, ModelConfiguration, range]:
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self._sequence_snapshot()[2])

    def __iter__(self) -> Iterator[ParameterShapeDescriptor]:
        plan, snapshot, indices = self._sequence_snapshot()
        for logical_index in indices:
            yield plan._descriptor_at(snapshot, logical_index)

    def __reversed__(self) -> Iterator[ParameterShapeDescriptor]:
        plan, snapshot, indices = self._sequence_snapshot()
        for logical_index in reversed(indices):
            yield plan._descriptor_at(snapshot, logical_index)

    def __reduce__(self) -> Never:
        raise ModelConfigurationError(self._non_persisted_message)

    def __reduce_ex__(self, _protocol: SupportsIndex) -> Never:
        raise ModelConfigurationError(self._non_persisted_message)

    def __getstate__(self) -> Never:
        raise ModelConfigurationError(self._non_persisted_message)

    @overload
    def __getitem__(self, index: SupportsIndex) -> ParameterShapeDescriptor: ...

    @overload
    def __getitem__(
        self,
        index: slice[SupportsIndex | None, SupportsIndex | None, SupportsIndex | None],
    ) -> _ParameterShapePlanSlice: ...

    def __getitem__(
        self,
        index: SupportsIndex
        | slice[SupportsIndex | None, SupportsIndex | None, SupportsIndex | None],
    ) -> ParameterShapeDescriptor | _ParameterShapePlanSlice:
        """Derive one descriptor or an O(1)-memory lazy slice by stable logical index."""

        plan, snapshot, indices = self._sequence_snapshot()
        if type(index) is slice:
            _validate_slice(index)
            return _ParameterShapePlanSlice(plan=plan, indices=indices[index])
        if type(index) is not int:
            raise ModelConfigurationError("parameter plan index must be an exact integer or slice")
        length = len(indices)
        logical_position = index + length if index < 0 else index
        if not 0 <= logical_position < length:
            raise IndexError("parameter plan index is outside the complete GRAPH inventory")
        return plan._descriptor_at(snapshot, indices[logical_position])


@final
class ParameterShapePlan(_IndexedParameterSequence):
    """Expose the complete GRAPH-001 inventory as an O(1)-memory immutable sequence."""

    __slots__ = ("_model_configuration",)
    _non_persisted_message: ClassVar[str] = "ParameterShapePlan is deliberately non-persisted"

    def __init__(
        self,
        *,
        construction_token: object,
        model_configuration: ModelConfiguration,
    ) -> None:
        if construction_token is not _CONSTRUCTION_TOKEN:
            raise ModelConfigurationError(
                "ParameterShapePlan is constructed only by plan_parameter_shapes"
            )
        object.__setattr__(
            self,
            "_model_configuration",
            _revalidate_model_configuration(model_configuration),
        )

    def __setattr__(self, name: str, value: object) -> Never:
        raise AttributeError("ParameterShapePlan is immutable")

    def _snapshot(self) -> ModelConfiguration:
        try:
            candidate = object.__getattribute__(self, "_model_configuration")
        except AttributeError as error:
            raise ModelConfigurationError(
                "ParameterShapePlan has incomplete forged state"
            ) from error
        return _revalidate_model_configuration(candidate)

    @staticmethod
    def _length(snapshot: ModelConfiguration) -> int:
        return _DESCRIPTORS_PER_BLOCK * snapshot.block_count + 3 + int(snapshot.output_bias)

    def _sequence_snapshot(self) -> tuple[ParameterShapePlan, ModelConfiguration, range]:
        snapshot = self._snapshot()
        return self, snapshot, range(self._length(snapshot))

    def index(
        self,
        value: object,
        start: SupportsIndex = 0,
        stop: SupportsIndex = sys.maxsize,
    ) -> int:
        if type(start) is not int or type(stop) is not int:
            raise ModelConfigurationError("parameter plan index bounds must be exact integers")
        snapshot = self._snapshot()
        length = self._length(snapshot)
        bounds = slice(start, stop).indices(length)
        for logical_index in range(*bounds):
            if self._descriptor_at(snapshot, logical_index) == value:
                return logical_index
        raise ValueError(f"{value!r} is not in parameter shape sequence")

    def __eq__(self, value: object) -> bool:
        return type(value) is ParameterShapePlan and self._snapshot() == value._snapshot()

    def __hash__(self) -> int:
        return hash(self._snapshot())

    def __repr__(self) -> str:
        return f"ParameterShapePlan(length={len(self)})"

    def __copy__(self) -> ParameterShapePlan:
        self._snapshot()
        return self

    def __deepcopy__(self, _memo: dict[int, object]) -> ParameterShapePlan:
        self._snapshot()
        return self

    def _descriptor_at(
        self,
        snapshot: ModelConfiguration,
        logical_index: int,
    ) -> ParameterShapeDescriptor:
        if logical_index == 0:
            return _descriptor(
                canonical_name="input_projection.weight",
                dimensions=(snapshot.model_width, snapshot.input_width),
                kind="matrix_weight",
                graph_role="input_projection_weight",
                block_ordinal=None,
            )
        block_region_end = 1 + _DESCRIPTORS_PER_BLOCK * snapshot.block_count
        if logical_index < block_region_end:
            block_ordinal, within_block = divmod(
                logical_index - 1,
                _DESCRIPTORS_PER_BLOCK,
            )
            return self._block_descriptor(snapshot, block_ordinal, within_block)
        if logical_index == block_region_end:
            return _descriptor(
                canonical_name="final_normalization.normalization_scale",
                dimensions=(snapshot.model_width,),
                kind="normalization_scale",
                graph_role="final_normalization_scale",
                block_ordinal=None,
            )
        if logical_index == block_region_end + 1:
            return _descriptor(
                canonical_name="output_projection.weight",
                dimensions=(snapshot.output_width, snapshot.model_width),
                kind="matrix_weight",
                graph_role="output_projection_weight",
                block_ordinal=None,
            )
        return _descriptor(
            canonical_name="output_projection.bias",
            dimensions=(snapshot.output_width,),
            kind="bias",
            graph_role="output_projection_bias",
            block_ordinal=None,
        )

    def _block_descriptor(
        self,
        snapshot: ModelConfiguration,
        block_ordinal: int,
        within_block: int,
    ) -> ParameterShapeDescriptor:
        prefix = f"blocks.{block_ordinal:08d}"
        match within_block:
            case 0:
                return _descriptor(
                    canonical_name=f"{prefix}.normalization_scale",
                    dimensions=(snapshot.model_width,),
                    kind="normalization_scale",
                    graph_role="block_normalization_scale",
                    block_ordinal=block_ordinal,
                )
            case 1:
                return _descriptor(
                    canonical_name=f"{prefix}.up_projection.weight",
                    dimensions=(snapshot.intermediate_width, snapshot.model_width),
                    kind="matrix_weight",
                    graph_role="block_up_projection_weight",
                    block_ordinal=block_ordinal,
                )
            case 2:
                return _descriptor(
                    canonical_name=f"{prefix}.gate_projection.weight",
                    dimensions=(snapshot.intermediate_width, snapshot.model_width),
                    kind="matrix_weight",
                    graph_role="block_gate_projection_weight",
                    block_ordinal=block_ordinal,
                )
            case _:
                return _descriptor(
                    canonical_name=f"{prefix}.down_projection.weight",
                    dimensions=(snapshot.model_width, snapshot.intermediate_width),
                    kind="matrix_weight",
                    graph_role="block_down_projection_weight",
                    block_ordinal=block_ordinal,
                )


@final
class _ParameterShapePlanSlice(_IndexedParameterSequence):
    __slots__ = ("_indices", "_plan")
    _non_persisted_message: ClassVar[str] = "parameter shape plan slices are non-persisted"

    def __init__(
        self,
        *,
        plan: ParameterShapePlan,
        indices: range,
    ) -> None:
        if type(plan) is not ParameterShapePlan or type(indices) is not range:
            raise ModelConfigurationError("parameter plan slice has invalid internal state")
        object.__setattr__(self, "_plan", plan)
        object.__setattr__(self, "_indices", indices)

    def __setattr__(self, name: str, value: object) -> Never:
        raise AttributeError("parameter plan slice is immutable")

    def _snapshot(self) -> tuple[ParameterShapePlan, ModelConfiguration, range]:
        try:
            plan = object.__getattribute__(self, "_plan")
            indices = object.__getattribute__(self, "_indices")
        except AttributeError as error:
            raise ModelConfigurationError(
                "parameter plan slice has incomplete forged state"
            ) from error
        if type(plan) is not ParameterShapePlan or type(indices) is not range:
            raise ModelConfigurationError("parameter plan slice has invalid current state")
        snapshot = plan._snapshot()
        plan_length = plan._length(snapshot)
        if len(indices) and not (0 <= indices[0] < plan_length and 0 <= indices[-1] < plan_length):
            raise ModelConfigurationError("parameter plan slice escapes the complete root plan")
        return plan, snapshot, indices

    def _sequence_snapshot(self) -> tuple[ParameterShapePlan, ModelConfiguration, range]:
        return self._snapshot()

    def __copy__(self) -> _ParameterShapePlanSlice:
        self._snapshot()
        return self

    def __deepcopy__(self, _memo: dict[int, object]) -> _ParameterShapePlanSlice:
        self._snapshot()
        return self


def _validate_slice(value: slice) -> None:
    for component in (value.start, value.stop, value.step):
        if component is not None and type(component) is not int:
            raise ModelConfigurationError("parameter plan slice bounds must be exact integers")


def plan_parameter_shapes(model_configuration: ModelConfiguration) -> ParameterShapePlan:
    """Derive the complete ordered GRAPH-001 descriptor sequence in constant retained memory."""

    snapshot = _revalidate_model_configuration(model_configuration)
    return ParameterShapePlan(
        construction_token=_CONSTRUCTION_TOKEN,
        model_configuration=snapshot,
    )


__all__ = [
    "GraphParameterRole",
    "ParameterKind",
    "ParameterShapeDescriptor",
    "ParameterShapePlan",
    "plan_parameter_shapes",
]
