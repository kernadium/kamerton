"""One Python-family authenticated reset-material reader; engine admission remains local."""

import hashlib
import hmac
import struct
from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass
from typing import Final, Literal, Never, Protocol, final

from kamerton_canonical.optimizer.neuron_reset.neuron_reset_event import NeuronResetEvent
from kamerton_canonical.optimizer.ports import (
    OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
    OPTIMIZER_RESET_PROVIDER_IDENTITY,
    OPTIMIZER_RESET_ROUTE_IDENTITY,
    OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult,
    OptimizerResetSelection,
    OptimizerResetSliceMaterial,
    OptimizerResetTensorMaterial,
    optimizer_reset_prng_semantics_id,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_reset_records import (
    reset_slice_sha256,
)
from kamerton_python_shared.configuration.identity_metadata import require_lower_sha256
from kamerton_python_shared.configuration.metadata import ModelDimensions, ParameterDescriptor
from kamerton_python_shared.initialization.values import (
    HostResetCoordinate,
    HostResetParameter,
)

type ParameterShapePlan = Iterable[ParameterDescriptor]
type ModelConfiguration = ModelDimensions


def require_retained_reset_materials(
    event: NeuronResetEvent,
    materialize: Callable[
        [tuple[HostResetCoordinate, ...]],
        tuple[tuple[HostResetParameter, ...], ...],
    ],
    refusal: Callable[[], Exception],
) -> None:
    """Check retained digests through the existing family sampler, never adopt or reset state."""

    coordinates = tuple(
        HostResetCoordinate(
            selected.block_number, selected.intermediate_index, selected.neuron_reset_generation
        )
        for selected in event.selected_slices
    )
    materials = materialize(coordinates)
    roles = ("up_projection_row", "gate_projection_row", "down_projection_column")
    for selected, triple in zip(event.selected_slices, materials, strict=True):
        for role, material in zip(roles, triple, strict=True):
            if reset_slice_sha256(
                material.schedule.descriptor.name.canonical_name, material.payload_bytes
            ) != getattr(selected, role + "_sha256"):
                raise refusal()


class ResetMaterialError(RuntimeError):
    """Carry the unchanged refusal category for each engine's local typed adapter."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


class _ResetMaterialProvider(Protocol):
    def materialize_reset_material(
        self, request: OptimizerResetMaterialRequest
    ) -> OptimizerResetMaterialResult: ...


class ResetMaterialReader:
    """Bind one native typed refusal to the family reset-material read operations."""

    def __init__(self, refusal: Callable[[ResetMaterialError], Exception]) -> None:
        self._refusal = refusal

    def block_weight_names(
        self, plan: ParameterShapePlan, block_number: int
    ) -> tuple[str, str, str]:
        try:
            return block_weight_names(plan, block_number)
        except ResetMaterialError as error:
            raise self._refusal(error) from error

    def intermediate_update_cohort_ordinal(
        self, model: ModelConfiguration, block_number: object, intermediate_index: object
    ) -> int:
        try:
            return intermediate_update_cohort_ordinal(model, block_number, intermediate_index)
        except ResetMaterialError as error:
            raise self._refusal(error) from error

    def authenticate_material_request(
        self, model: ModelConfiguration, generation: str, request: object
    ) -> OptimizerResetMaterialRequest:
        try:
            return authenticate_material_request(model, generation, request)
        except ResetMaterialError as error:
            raise self._refusal(error) from error

    def authenticate_and_decode_material(
        self,
        plan: ParameterShapePlan,
        model: ModelConfiguration,
        generation: str,
        request: OptimizerResetMaterialRequest,
        result: object,
    ) -> tuple[DecodedResetSlice, ...]:
        try:
            return authenticate_and_decode_material(plan, model, generation, request, result)
        except ResetMaterialError as error:
            raise self._refusal(error) from error

    def materialize_slices[Material, Slice](
        self,
        context: tuple[ModelConfiguration, ParameterShapePlan],
        generation: str,
        build_request: Callable[[], OptimizerResetMaterialRequest],
        provider_binding: tuple[type[object], _ResetMaterialProvider],
        builders: tuple[
            Callable[[str, Literal[0, 1], int, bytes], Material],
            Callable[[OptimizerResetSelection, Material, Material, Material], Slice],
        ],
    ) -> tuple[Slice, ...]:
        """Authenticate request/response reset material and snapshot each three-slice cohort."""

        model, plan = context
        provider_type, provider = provider_binding
        snapshot_material, build_slice = builders
        material_request = self.authenticate_material_request(model, generation, build_request())
        authority = build_request()
        if not isinstance(provider, provider_type):
            raise self._refusal(
                ResetMaterialError(
                    "invalid_artifact",
                    "optimizer reset material provider does not implement its exact port",
                )
            )
        decoded = self.authenticate_and_decode_material(
            plan,
            model,
            generation,
            authority,
            provider.materialize_reset_material(material_request),
        )
        return tuple(
            build_slice(
                item.selection,
                snapshot_material(
                    names[0], 0, item.selection.intermediate_index, item.up_projection_row
                ),
                snapshot_material(
                    names[1], 0, item.selection.intermediate_index, item.gate_projection_row
                ),
                snapshot_material(
                    names[2], 1, item.selection.intermediate_index, item.down_projection_column
                ),
            )
            for item in decoded
            for names in (self.block_weight_names(plan, item.selection.block_number),)
        )


# Contract (PRNG-001 explicit_neuron_reset generation domain [1, 30023997]).
MAXIMUM_NEURON_RESET_GENERATION: Final = 30_023_997
# Derived: a bounded read size; any positive size yields the same bytes, only peak memory moves.
_CHUNK_BYTE_COUNT: Final = 1 << 16
_BINARY32_BYTE_COUNT: Final = 4
_BINARY32_EXPONENT_MASK: Final = 0x7F80_0000  # Contract: IEEE binary32 all-ones exponent.
_MAXIMUM_U64: Final = (1 << 64) - 1


_BLOCK_WEIGHT_ROLES: Final = (
    "block_up_projection_weight",
    "block_gate_projection_weight",
    "block_down_projection_weight",
)
_SLICE_ROLES: Final = ("up_projection_row", "gate_projection_row", "down_projection_column")


def _refuse(message: str) -> Never:
    raise ResetMaterialError("invalid_artifact", message)


def _require_sha256(value: object, role: str) -> str:
    return require_lower_sha256(value, _refuse, f"optimizer reset {role} must be lowercase SHA-256")


def intermediate_cohort_ordinal(
    configuration: ModelDimensions, block_number: int, intermediate_index: int
) -> int:
    """Reuse the saved GRAPH-001 block-intermediate cohort addressing."""

    return (
        configuration.model_width
        + block_number * (configuration.model_width + configuration.intermediate_width)
        + configuration.model_width
        + intermediate_index
    )


def require_binary32_reset_image(
    selected: tuple[bool, ...], before: tuple[int, ...], after: tuple[int, ...]
) -> None:
    """Preserve the saved exact selected-zero/unselected-unchanged moment predicate."""

    for chosen, old, new in zip(selected, before, after, strict=True):
        if new != (0 if chosen else old):
            _refuse("binary32 optimizer moments do not match the exact reset image")


@final
@dataclass(frozen=True, slots=True)
class DecodedResetSlice:
    """One authenticated selection with its three private little-endian binary32 payloads."""

    selection: OptimizerResetSelection
    up_projection_row: bytes
    gate_projection_row: bytes
    down_projection_column: bytes


def block_weight_names(plan: ParameterShapePlan, block_number: int) -> tuple[str, str, str]:
    """Resolve one block's weight names from the consumer's authenticated parameter plan."""

    names = {
        entry.graph_role: entry.name.canonical_name
        for entry in plan
        if entry.block_ordinal == block_number and entry.graph_role in _BLOCK_WEIGHT_ROLES
    }
    if len(names) != len(_BLOCK_WEIGHT_ROLES):
        _refuse("optimizer reset block lacks its exact up/gate/down weight triple")
    up_name, gate_name, down_name = (names[role] for role in _BLOCK_WEIGHT_ROLES)
    return up_name, gate_name, down_name


def intermediate_update_cohort_ordinal(
    model: ModelConfiguration, block_number: object, intermediate_index: object
) -> int:
    """Return the OPT-AGE-001 cohort ordinal of one block-intermediate neuron slice."""

    if type(block_number) is not int or not 0 <= block_number < model.block_count:
        _refuse("optimizer reset block_number is outside the parameter plan")
    if type(intermediate_index) is not int or not 0 <= intermediate_index < (
        model.intermediate_width
    ):
        _refuse("optimizer reset intermediate_index is outside the parameter plan")
    # OPT-AGE-001: D input-projection cohorts, then per block D residual rows and F neurons.
    return intermediate_cohort_ordinal(model, block_number, intermediate_index)


def _authenticate_selections(model: ModelConfiguration, selections: object) -> None:
    if type(selections) is not tuple or not selections:
        _refuse("optimizer reset material selections must be a nonempty tuple")
    prior: tuple[int, int] | None = None
    for selection in selections:
        if type(selection) is not OptimizerResetSelection:
            _refuse("optimizer reset material selections must be exact seam selections")
        ordinal = intermediate_update_cohort_ordinal(
            model, selection.block_number, selection.intermediate_index
        )
        coordinate = (selection.block_number, selection.intermediate_index)
        if prior is not None and coordinate <= prior:
            _refuse("optimizer reset material selections must be sorted and unique")
        if type(selection.update_cohort_ordinal) is not int or (
            selection.update_cohort_ordinal != ordinal
        ):
            _refuse("optimizer reset selection cohort ordinal is not derived from its coordinate")
        if type(selection.neuron_reset_generation) is not int or not (
            1 <= selection.neuron_reset_generation <= MAXIMUM_NEURON_RESET_GENERATION
        ):
            _refuse("optimizer reset selection generation is outside PRNG-001")
        prior = coordinate


def authenticate_material_request(
    model: ModelConfiguration, current_parameter_generation_id: str, request: object
) -> OptimizerResetMaterialRequest:
    """Authenticate the complete seam request before any provider or decoder sees it."""

    if type(request) is not OptimizerResetMaterialRequest:
        _refuse("optimizer reset material request must be the exact seam request")
    if (
        type(request.configuration_identity) is not str
        or request.configuration_identity != OPTIMIZER_RESET_CONFIGURATION_IDENTITY
    ):
        _refuse("optimizer reset material request configuration identity differs")
    _require_sha256(request.configuration_digest, "material configuration digest")
    if request.current_parameter_generation_id != _require_sha256(
        current_parameter_generation_id, "current parameter generation"
    ):
        _refuse("optimizer reset material request parameter generation differs")
    if type(request.parameter_seed_identity) is not str or not request.parameter_seed_identity:
        _refuse("optimizer reset material request parameter seed identity is absent")
    _require_sha256(request.initialization_lineage_identity_sha256, "material lineage identity")
    if (
        type(request.prng_semantics_id) is not str
        or request.prng_semantics_id != optimizer_reset_prng_semantics_id()
    ):
        _refuse("optimizer reset material request PRNG identity differs")
    _authenticate_selections(model, request.selections)
    return request


def _read_payload(material: OptimizerResetTensorMaterial, byte_count: int) -> bytes:
    source = material.little_endian_fp32_source
    if type(source.byte_count) is not int or source.byte_count != byte_count:
        _refuse("optimizer reset material byte count differs from its extent")
    buffer = bytearray()
    stream = source.open_source()
    try:
        while len(buffer) < byte_count:
            requested = min(byte_count - len(buffer), _CHUNK_BYTE_COUNT)
            chunk = stream.read(requested)
            if type(chunk) is not bytes or not chunk or len(chunk) > requested:
                _refuse("optimizer reset material source violates its exact byte extent")
            buffer += chunk
        trailing = stream.read(1)
        if type(trailing) is not bytes or trailing:
            _refuse("optimizer reset material source violates its exact byte extent")
    finally:
        stream.close()
    return bytes(buffer)


def _decode_tensor(
    material: object, parameter_name: str, axis: int, fixed_index: int, extent: int
) -> bytes:
    if type(material) is not OptimizerResetTensorMaterial:
        _refuse("optimizer reset slice entries must be exact seam tensor material")
    observed_axis: object = material.axis
    if (
        type(material.parameter_name) is not str
        or material.parameter_name != parameter_name
        or type(observed_axis) is not int
        or observed_axis != axis
        or type(material.fixed_index) is not int
        or material.fixed_index != fixed_index
        or type(material.extent) is not int
        or material.extent != extent
        or type(material.element_count) is not int
        or material.element_count != extent
        or not 1 <= extent <= _MAXIMUM_U64 // _BINARY32_BYTE_COUNT
    ):
        _refuse("optimizer reset tensor name, axis, fixed index or extent differs")
    expected = _require_sha256(material.payload_sha256, "material payload digest")
    payload = _read_payload(material, extent * _BINARY32_BYTE_COUNT)
    if not hmac.compare_digest(hashlib.sha256(payload).hexdigest(), expected):
        _refuse("optimizer reset material payload SHA-256 differs")
    if any(
        bits & _BINARY32_EXPONENT_MASK == _BINARY32_EXPONENT_MASK
        for (bits,) in struct.iter_unpack("<I", payload)
    ):
        # PROTOCOL-001 exit_3 names reset material: a non-finite failure, not a format one.
        raise ResetMaterialError(
            "nonfinite_value",
            "optimizer reset material must contain finite binary32",
        )
    return payload


def _decode_slice(
    plan: ParameterShapePlan,
    model: ModelConfiguration,
    selection: OptimizerResetSelection,
    materialized: object,
) -> DecodedResetSlice:
    if type(materialized) is not OptimizerResetSliceMaterial:
        _refuse("optimizer reset provider slices must be exact seam slice material")
    if type(materialized.selection) is not OptimizerResetSelection or (
        materialized.selection != selection
    ):
        _refuse("optimizer reset provider selection binding differs")
    up_name, gate_name, down_name = block_weight_names(plan, selection.block_number)
    index, width = selection.intermediate_index, model.model_width
    return DecodedResetSlice(
        selection,
        _decode_tensor(materialized.up_projection_row, up_name, 0, index, width),
        _decode_tensor(materialized.gate_projection_row, gate_name, 0, index, width),
        _decode_tensor(materialized.down_projection_column, down_name, 1, index, width),
    )


def _source_closers(result: OptimizerResetMaterialResult) -> tuple[Callable[[], object], ...]:
    closers: dict[int, Callable[[], object]] = {}
    slices: object = result.slices
    for materialized in slices if type(slices) is tuple else ():
        for role in _SLICE_ROLES:
            material = getattr(materialized, role, None)
            source = getattr(material, "little_endian_fp32_source", None)
            close = getattr(source, "close", None)
            if callable(close):
                closers.setdefault(id(source), close)
    return tuple(closers.values())


def _close_all(closers: tuple[Callable[[], object], ...]) -> None:
    # Every source is closed before the first close failure is exposed.
    first: BaseException | None = None
    for close in closers:
        try:
            close()
        except BaseException as error:
            first = first or error
    if first is not None:
        raise first


def authenticate_and_decode_material(
    plan: ParameterShapePlan,
    model: ModelConfiguration,
    current_parameter_generation_id: str,
    request: OptimizerResetMaterialRequest,
    result: object,
) -> tuple[DecodedResetSlice, ...]:
    """Authenticate every result field, decode private copies, then close every source."""

    if type(result) is not OptimizerResetMaterialResult:
        _refuse("optimizer reset provider result must be the exact seam result")
    closers = _source_closers(result)
    try:
        authenticate_material_request(model, current_parameter_generation_id, request)
        if type(result.request) is not OptimizerResetMaterialRequest or result.request != request:
            _refuse("optimizer reset provider did not echo the exact request")
        if (
            result.provider_identity != OPTIMIZER_RESET_PROVIDER_IDENTITY
            or result.route_identity != OPTIMIZER_RESET_ROUTE_IDENTITY
            or type(result.seed_identity) is not str
            or result.seed_identity != request.parameter_seed_identity
            or not hmac.compare_digest(
                _require_sha256(
                    result.initialization_lineage_identity_sha256, "provider lineage identity"
                ),
                request.initialization_lineage_identity_sha256,
            )
        ):
            _refuse("optimizer reset provider, route, seed or lineage identity differs")
        if type(result.slices) is not tuple or len(result.slices) != len(request.selections):
            _refuse("optimizer reset provider slice inventory differs")
        decoded = tuple(
            _decode_slice(plan, model, selection, materialized)
            for selection, materialized in zip(request.selections, result.slices, strict=True)
        )
    except BaseException:
        for close in closers:
            with suppress(BaseException):
                close()
        raise
    _close_all(closers)
    return decoded


__all__ = [
    "MAXIMUM_NEURON_RESET_GENERATION",
    "DecodedResetSlice",
    "ResetMaterialError",
    "authenticate_and_decode_material",
    "authenticate_material_request",
    "block_weight_names",
    "intermediate_cohort_ordinal",
    "intermediate_update_cohort_ordinal",
    "require_binary32_reset_image",
]
