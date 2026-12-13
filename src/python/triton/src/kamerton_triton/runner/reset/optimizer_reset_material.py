"""python_triton-owned reset-material provider for the optimizer reset seam.

The provider implements the OptimizerResetMaterialProviderPort that optimizer.reset_validation
consumes through OptimizerResetPorts.reset_material_provider. It authenticates one immutable
authority snapshot at construction (runner.reset._reset_material_authority) and every request
completely before any sampling, then returns, per selection and in request order, the
up_projection row, gate_projection row and down_projection column produced by
engine.parameters.neuron_reset_weights with the shared family's initialization math. No canonical
engine or runner implementation is imported: the request/result records and seam constants come
from the designated optimizer.ports contract leaf, and lineage decoding from the designated
initialization-record contract leaf.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import re
from dataclasses import dataclass, replace
from typing import BinaryIO, Never, final

from kamerton_canonical.optimizer.ports import (
    OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
    OPTIMIZER_RESET_PROVIDER_IDENTITY,
    OPTIMIZER_RESET_ROUTE_IDENTITY,
    OptimizerResetMaterialProviderPort,
    OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult,
    OptimizerResetSelection,
    OptimizerResetSliceMaterial,
    OptimizerResetTensorMaterial,
    optimizer_reset_prng_semantics_id,
)
from kamerton_python_shared.random_number_generation import (
    ResetAddressError,
    require_reset_generation,
)

from kamerton_triton.configuration import ModelConfiguration
from kamerton_triton.engine.errors import (
    ParameterInitializationError,
    ParameterInitializationErrorCode,
)
from kamerton_triton.engine.parameters.neuron_reset_weights import (
    NeuronResetCoordinate,
    NeuronResetDrawSchedule,
    NeuronResetSliceMaterial,
    materialize_neuron_reset_weights,
)

from ._reset_material_authority import (
    AuthenticatedResetLineage,
    OptimizerResetAuthority,
    ResetAuthorityFields,
    ResetMaterialError,
    ResetMaterialErrorCode,
    authenticate_reset_lineage,
)

_LOWER_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)


def _refuse(code: ResetMaterialErrorCode, message: str) -> Never:
    raise ResetMaterialError(code, message)


@final
class _LittleEndianBinary32Source:
    """Expose one immutable reset payload through fresh bounded passes for one operation."""

    __slots__ = ("_byte_count", "_closed", "_payload")

    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self._byte_count = len(payload)
        self._closed = False

    @property
    def byte_count(self) -> int:
        return self._byte_count

    def open_source(self) -> BinaryIO:
        if self._closed:
            _refuse(ResetMaterialErrorCode.SOURCE_CLOSED, "reset payload source is closed")
        return io.BytesIO(self._payload)

    def close(self) -> None:
        self._closed = True
        self._payload = b""


def _is_sha256(value: object) -> bool:
    return type(value) is str and _LOWER_SHA256.fullmatch(value) is not None


def _is_index(value: object, extent: int) -> bool:
    return type(value) is int and 0 <= value < extent


def _snapshot_request(value: object) -> OptimizerResetMaterialRequest:
    if type(value) is not OptimizerResetMaterialRequest:
        _refuse(
            ResetMaterialErrorCode.INVALID_REQUEST,
            "request must be an exact OptimizerResetMaterialRequest",
        )
    try:
        return replace(value)
    except (AttributeError, TypeError) as error:
        raise ResetMaterialError(
            ResetMaterialErrorCode.INVALID_REQUEST,
            "request must be a complete OptimizerResetMaterialRequest",
        ) from error


def _require_request_identities(request: OptimizerResetMaterialRequest) -> None:
    if (
        type(request.configuration_identity) is not str
        or request.configuration_identity != OPTIMIZER_RESET_CONFIGURATION_IDENTITY
        or not _is_sha256(request.configuration_digest)
        or not _is_sha256(request.current_parameter_generation_id)
        or not _is_sha256(request.initialization_lineage_identity_sha256)
        or type(request.parameter_seed_identity) is not str
        or not request.parameter_seed_identity
    ):
        _refuse(
            ResetMaterialErrorCode.INVALID_REQUEST,
            "reset request configuration, generation, lineage or seed identity is malformed",
        )


def _require_request_authority(
    request: OptimizerResetMaterialRequest,
    lineage: AuthenticatedResetLineage,
) -> None:
    record = lineage.initialization_record
    if request.configuration_digest != lineage.authority.configuration_digest:
        _refuse(
            ResetMaterialErrorCode.REQUEST_CONFIGURATION_MISMATCH,
            "reset request configuration digest differs from the authority",
        )
    if not hmac.compare_digest(
        request.initialization_lineage_identity_sha256,
        lineage.authority.initialization_record_digest,
    ):
        _refuse(
            ResetMaterialErrorCode.REQUEST_LINEAGE_MISMATCH,
            "reset request initialization lineage differs from the authenticated record",
        )
    if request.parameter_seed_identity != record.parameter_seed:
        _refuse(
            ResetMaterialErrorCode.REQUEST_SEED_MISMATCH,
            "reset request parameter seed differs from the authenticated record",
        )
    if (
        type(request.prng_semantics_id) is not str
        or request.prng_semantics_id != optimizer_reset_prng_semantics_id()
    ):
        _refuse(
            ResetMaterialErrorCode.REQUEST_PRNG_MISMATCH,
            "reset request PRNG semantics differ from the source-owned reset law",
        )


def _admitted_coordinate(selection: object, model: ModelConfiguration) -> NeuronResetCoordinate:
    if type(selection) is not OptimizerResetSelection:
        _refuse(
            ResetMaterialErrorCode.INVALID_SELECTION,
            "each reset selection must be an exact OptimizerResetSelection",
        )
    block_number = selection.block_number
    intermediate_index = selection.intermediate_index
    if not _is_index(block_number, model.block_count) or not _is_index(
        intermediate_index, model.intermediate_width
    ):
        _refuse(
            ResetMaterialErrorCode.SELECTION_OUTSIDE_PLAN,
            "reset selection is outside the GRAPH-001 block-intermediate inventory",
        )
    # update_cohort_ordinal = D + b*(D+F) + D + i; OPT-AGE-001 index_formulas.block_intermediate
    expected_cohort = (
        model.model_width
        + block_number * (model.model_width + model.intermediate_width)
        + model.model_width
        + intermediate_index
    )
    if (
        type(selection.update_cohort_ordinal) is not int
        or selection.update_cohort_ordinal != expected_cohort
    ):
        _refuse(
            ResetMaterialErrorCode.SELECTION_COHORT_MISMATCH,
            "reset selection update_cohort_ordinal is not derived from its coordinate",
        )
    generation = selection.neuron_reset_generation
    try:
        require_reset_generation(generation)
    except ResetAddressError:
        _refuse(
            ResetMaterialErrorCode.GENERATION_OUTSIDE_DOMAIN,
            "reset selection generation is outside the PRNG-001 domain 1..30023997",
        )
    return NeuronResetCoordinate(
        block_number=block_number,
        intermediate_index=intermediate_index,
        neuron_reset_generation=generation,
    )


def _admitted_coordinates(
    selections: object,
    model: ModelConfiguration,
) -> tuple[NeuronResetCoordinate, ...]:
    if type(selections) is not tuple or not selections:
        _refuse(
            ResetMaterialErrorCode.INVALID_SELECTION,
            "reset selections must be a nonempty tuple",
        )
    coordinates: list[NeuronResetCoordinate] = []
    for selection in selections:
        coordinate = _admitted_coordinate(selection, model)
        if coordinates and (coordinate.block_number, coordinate.intermediate_index) <= (
            coordinates[-1].block_number,
            coordinates[-1].intermediate_index,
        ):
            _refuse(
                ResetMaterialErrorCode.INVALID_SELECTION,
                "reset selections must be numerically sorted and unique",
            )
        coordinates.append(coordinate)
    return tuple(coordinates)


def _materialize(
    lineage: AuthenticatedResetLineage,
    coordinates: tuple[NeuronResetCoordinate, ...],
) -> tuple[NeuronResetSliceMaterial, ...]:
    try:
        return materialize_neuron_reset_weights(
            lineage.model_configuration, lineage.parameter_seed, coordinates
        )
    except ParameterInitializationError as error:
        code = (
            ResetMaterialErrorCode.ALLOCATION_FAILED
            if error.code is ParameterInitializationErrorCode.ALLOCATION_FAILED
            else ResetMaterialErrorCode.MATERIALIZATION_FAILED
        )
        raise ResetMaterialError(
            code, f"python_triton reset-weight materialization refused: {error.code.value}"
        ) from error


def _tensor_material(
    schedule: NeuronResetDrawSchedule,
    fixed_index: int,
    payload: bytes,
    sources: list[_LittleEndianBinary32Source],
) -> OptimizerResetTensorMaterial:
    payload_sha256 = hashlib.sha256(payload).hexdigest()
    source = _LittleEndianBinary32Source(payload)
    sources.append(source)
    return OptimizerResetTensorMaterial(
        parameter_name=schedule.parameter_name,
        axis=schedule.axis,
        fixed_index=fixed_index,
        extent=len(schedule.block_counters),
        element_count=len(schedule.block_counters),
        little_endian_fp32_source=source,
        payload_sha256=payload_sha256,
    )


def _slice_materials(
    selections: tuple[OptimizerResetSelection, ...],
    materials: tuple[NeuronResetSliceMaterial, ...],
) -> tuple[OptimizerResetSliceMaterial, ...]:
    sources: list[_LittleEndianBinary32Source] = []
    try:
        return tuple(
            OptimizerResetSliceMaterial(
                selection=selection,
                up_projection_row=_tensor_material(
                    material.plan.up_projection_row,
                    selection.intermediate_index,
                    material.up_projection_row,
                    sources,
                ),
                gate_projection_row=_tensor_material(
                    material.plan.gate_projection_row,
                    selection.intermediate_index,
                    material.gate_projection_row,
                    sources,
                ),
                down_projection_column=_tensor_material(
                    material.plan.down_projection_column,
                    selection.intermediate_index,
                    material.down_projection_column,
                    sources,
                ),
            )
            for selection, material in zip(selections, materials, strict=True)
        )
    except BaseException:
        for source in sources:
            source.close()
        raise


@final
@dataclass(frozen=True, slots=True)
class _TritonOptimizerResetMaterialProvider:
    """Materialize explicit-neuron-reset slices from one authenticated lineage."""

    lineage: AuthenticatedResetLineage

    def materialize_reset_material(
        self, request: OptimizerResetMaterialRequest
    ) -> OptimizerResetMaterialResult:
        """Authenticate the complete request, then return every requested slice or refuse."""

        captured = _snapshot_request(request)
        _require_request_identities(captured)
        _require_request_authority(captured, self.lineage)
        coordinates = _admitted_coordinates(captured.selections, self.lineage.model_configuration)
        materials = _materialize(self.lineage, coordinates)
        return OptimizerResetMaterialResult(
            request=captured,
            provider_identity=OPTIMIZER_RESET_PROVIDER_IDENTITY,
            seed_identity=captured.parameter_seed_identity,
            route_identity=OPTIMIZER_RESET_ROUTE_IDENTITY,
            initialization_lineage_identity_sha256=(
                captured.initialization_lineage_identity_sha256
            ),
            slices=_slice_materials(captured.selections, materials),
        )


def optimizer_reset_material_provider(
    *,
    authority: ResetAuthorityFields,
) -> OptimizerResetMaterialProviderPort:
    """Authenticate one authority snapshot and return Triton's own reset-material provider."""

    return _TritonOptimizerResetMaterialProvider(authenticate_reset_lineage(authority))


__all__ = [
    "OptimizerResetAuthority",
    "ResetAuthorityFields",
    "ResetMaterialError",
    "ResetMaterialErrorCode",
    "optimizer_reset_material_provider",
]
