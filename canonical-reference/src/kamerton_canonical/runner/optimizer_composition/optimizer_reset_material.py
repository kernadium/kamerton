"""Canonical runner adapter for authenticated optimizer reset material."""

import hashlib
import hmac
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import BinaryIO, Final, cast, final

import numpy as np

from ...configuration import (
    ConfigurationRecord,
    InitializationRecordError,
    model_sha256,
    parse_configuration,
    plan_parameter_shapes,
    validate_configuration,
)
from ...data_type import FloatTensor
from ...engine import NeuronResetSliceAddress, NeuronResetWeightSlices
from ...engine import initialization as engine_initialization
from ...optimizer.artifact_ports import _cleanup_all, _cleanup_scope, _suppress_cleanup_failures
from ...optimizer.neuron_reset.neuron_reset_material import (
    authenticate_reset_material_request,
    block_weight_names,
)
from ...optimizer.ports import (
    OPTIMIZER_RESET_PROVIDER_IDENTITY,
    OPTIMIZER_RESET_ROUTE_IDENTITY,
    OptimizerParameterPlan,
    OptimizerParameterSpec,
    OptimizerResetMaterialError,
    OptimizerResetMaterialProviderPort,
    OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult,
    OptimizerResetSelection,
    OptimizerResetSliceMaterial,
    OptimizerResetTensorAxis,
    OptimizerResetTensorMaterial,
    optimizer_parameter_specifications,
)
from ..protocol.initialization_record import InitializationRecord, decode_initialization_record

_RESET_SOURCE_CHUNK_BYTE_COUNT: Final = 1 << 16


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerResetAuthority:
    """Carry the exact configuration and initialization-record byte authorities."""

    configuration_payload: bytes
    configuration_byte_count: int
    configuration_digest: str
    initialization_record_payload: bytes
    initialization_record_byte_count: int
    initialization_record_digest: str


def _snapshot_authority(value: object) -> OptimizerResetAuthority:
    if type(value) is not OptimizerResetAuthority:
        raise OptimizerResetMaterialError("authority must be an exact OptimizerResetAuthority")
    try:
        return replace(value)
    except AttributeError as error:
        raise OptimizerResetMaterialError(
            "authority must be a complete OptimizerResetAuthority"
        ) from error


class _Float32Stream:
    def __init__(self, tensor: FloatTensor) -> None:
        self._flat = tensor.reshape(-1)
        self._byte_count = tensor.size * 4
        self._offset = 0
        self._closed = False

    def read(self, size: int = -1) -> bytes:
        if self._closed:
            raise ValueError("I/O operation on closed reset tensor source")
        remaining = self._byte_count - self._offset
        if remaining == 0 or size == 0:
            return b""
        requested = min(
            remaining,
            _RESET_SOURCE_CHUNK_BYTE_COUNT if size < 0 else size,
            _RESET_SOURCE_CHUNK_BYTE_COUNT,
        )
        start_element = self._offset // 4
        end_offset = self._offset + requested
        end_element = (end_offset + 3) // 4
        segment_start = self._offset - start_element * 4
        encoded = self._flat[start_element:end_element].astype("<f4", copy=False).tobytes(order="C")
        payload = encoded[segment_start : segment_start + requested]
        self._offset = end_offset
        return payload

    def close(self) -> None:
        self._closed = True


class _Float32Source:
    def __init__(self, tensor: FloatTensor) -> None:
        self._tensor = tensor
        self._closed = False

    @property
    def byte_count(self) -> int:
        return self._tensor.size * 4

    def open_source(self) -> BinaryIO:
        if self._closed:
            raise OptimizerResetMaterialError("reset tensor source is closed")
        return cast(BinaryIO, _Float32Stream(self._tensor))

    def close(self) -> None:
        if self._closed:
            return
        self._tensor.fill(np.float32(0.0))
        self._closed = True


def _source_sha256(source: _Float32Source) -> str:
    digest = hashlib.sha256()
    stream = source.open_source()
    with _cleanup_scope(stream.close):
        while chunk := stream.read(_RESET_SOURCE_CHUNK_BYTE_COUNT):
            digest.update(chunk)
    return digest.hexdigest()


def _training_configuration(
    configuration_payload: bytes,
    configuration_byte_count: int,
    configuration_digest: str,
) -> ConfigurationRecord:
    parsed = parse_configuration(
        configuration_payload,
        expected_byte_count=configuration_byte_count,
        expected_sha256=configuration_digest,
    )
    value = validate_configuration(parsed)
    if value.optimizer_configuration is None:
        raise OptimizerResetMaterialError(
            "optimizer operation requires a training ConfigurationRecord"
        )
    return value


def _tensor_material(
    *,
    parameter_name: str,
    axis: OptimizerResetTensorAxis,
    fixed_index: int,
    tensor: FloatTensor,
) -> OptimizerResetTensorMaterial:
    contiguous = cast(
        FloatTensor,
        np.require(tensor, dtype=np.float32, requirements=("C", "O", "W")),
    )
    source = _Float32Source(contiguous)
    try:
        return OptimizerResetTensorMaterial(
            parameter_name=parameter_name,
            axis=axis,
            fixed_index=fixed_index,
            extent=contiguous.size,
            element_count=contiguous.size,
            little_endian_fp32_source=source,
            payload_sha256=_source_sha256(source),
        )
    except BaseException:
        _suppress_cleanup_failures(source.close)
        raise


def _close_slice_sources(value: OptimizerResetSliceMaterial) -> None:
    _cleanup_all(
        value.up_projection_row.little_endian_fp32_source.close,
        value.gate_projection_row.little_endian_fp32_source.close,
        value.down_projection_column.little_endian_fp32_source.close,
    )


def _slice_material(
    *,
    specifications: Sequence[OptimizerParameterSpec],
    selection: OptimizerResetSelection,
    materialized: NeuronResetWeightSlices,
) -> OptimizerResetSliceMaterial:
    up_name, gate_name, down_name = block_weight_names(specifications, selection.block_number)
    materials: list[OptimizerResetTensorMaterial] = []
    try:
        for parameter_name, axis, tensor in (
            (up_name, 0, materialized.up_projection_row),
            (gate_name, 0, materialized.gate_projection_row),
            (down_name, 1, materialized.down_projection_column),
        ):
            materials.append(
                _tensor_material(
                    parameter_name=parameter_name,
                    axis=cast(OptimizerResetTensorAxis, axis),
                    fixed_index=selection.intermediate_index,
                    tensor=tensor,
                )
            )
        return OptimizerResetSliceMaterial(
            selection=selection,
            up_projection_row=materials[0],
            gate_projection_row=materials[1],
            down_projection_column=materials[2],
        )
    except BaseException:
        _suppress_cleanup_failures(
            *(material.little_endian_fp32_source.close for material in materials)
        )
        raise


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class _CanonicalOptimizerResetMaterialProvider:
    """Adapt canonical initialization sampling to authenticated immutable reset DTOs."""

    authority: OptimizerResetAuthority
    configuration_record: ConfigurationRecord
    parameter_plan: OptimizerParameterPlan

    def _initialization_record(self) -> InitializationRecord:
        try:
            record = decode_initialization_record(
                self.authority.initialization_record_payload,
                expected_byte_count=self.authority.initialization_record_byte_count,
                expected_sha256=self.authority.initialization_record_digest,
            )
        except InitializationRecordError as error:
            raise OptimizerResetMaterialError(
                "reset initialization record authentication failed"
            ) from error
        if record.model_sha256 != model_sha256(self.configuration_record.model_configuration):
            raise OptimizerResetMaterialError(
                "initialization record model identity differs from reset configuration"
            )
        if record.initial_state_tensorpack_or_null is None:
            raise OptimizerResetMaterialError(
                "training reset requires initialization lineage with initial optimizer state"
            )
        return record

    def _authenticated_request(self, value: object) -> tuple[OptimizerResetMaterialRequest, int]:
        if type(value) is not OptimizerResetMaterialRequest:
            raise OptimizerResetMaterialError(
                "request must be an exact OptimizerResetMaterialRequest"
            )
        try:
            request = replace(value)
        except AttributeError as error:
            raise OptimizerResetMaterialError(
                "request must be a complete OptimizerResetMaterialRequest"
            ) from error
        authenticate_reset_material_request(
            parameter_plan=self.parameter_plan,
            current_parameter_generation_id=request.current_parameter_generation_id,
            request=request,
        )
        if request.configuration_digest != self.authority.configuration_digest:
            raise OptimizerResetMaterialError("reset request configuration digest mismatch")
        initialization_record = self._initialization_record()
        if not hmac.compare_digest(
            request.initialization_lineage_identity_sha256,
            self.authority.initialization_record_digest,
        ):
            raise OptimizerResetMaterialError(
                "reset request initialization lineage differs from authenticated record"
            )
        if request.parameter_seed_identity != initialization_record.parameter_seed:
            raise OptimizerResetMaterialError(
                "reset request parameter seed differs from authenticated record"
            )
        return request, int(initialization_record.parameter_seed[2:], 16)

    def materialize_reset_material(
        self, request: OptimizerResetMaterialRequest
    ) -> OptimizerResetMaterialResult:
        """Materialize all requested slices privately and return one complete result."""

        request, parameter_seed = self._authenticated_request(request)
        graph_configuration = self.configuration_record.model_configuration
        specifications = optimizer_parameter_specifications(self.parameter_plan)
        slices: list[OptimizerResetSliceMaterial] = []
        try:
            for selection in request.selections:
                materialized = engine_initialization._materialize_neuron_reset_weights_from_seed(
                    configuration=graph_configuration,
                    parameter_seed=parameter_seed,
                    slice_address=NeuronResetSliceAddress(
                        block_number=selection.block_number,
                        intermediate_index=selection.intermediate_index,
                        neuron_reset_generation=selection.neuron_reset_generation,
                    ),
                )
                slices.append(
                    _slice_material(
                        specifications=specifications,
                        selection=selection,
                        materialized=materialized,
                    )
                )
            return OptimizerResetMaterialResult(
                request=request,
                provider_identity=OPTIMIZER_RESET_PROVIDER_IDENTITY,
                seed_identity=request.parameter_seed_identity,
                route_identity=OPTIMIZER_RESET_ROUTE_IDENTITY,
                initialization_lineage_identity_sha256=(
                    request.initialization_lineage_identity_sha256
                ),
                slices=tuple(slices),
            )
        except BaseException:
            _suppress_cleanup_failures(
                *(
                    material.little_endian_fp32_source.close
                    for materialized_slice in slices
                    for material in (
                        materialized_slice.up_projection_row,
                        materialized_slice.gate_projection_row,
                        materialized_slice.down_projection_column,
                    )
                )
            )
            raise


def canonical_optimizer_reset_material_provider(
    *,
    authority: OptimizerResetAuthority,
) -> OptimizerResetMaterialProviderPort:
    """Compose reset sampling from authenticated configuration and initialization lineage."""

    authority = _snapshot_authority(authority)
    configuration_record = _training_configuration(
        authority.configuration_payload,
        authority.configuration_byte_count,
        authority.configuration_digest,
    )
    provider = _CanonicalOptimizerResetMaterialProvider(
        authority=authority,
        configuration_record=configuration_record,
        parameter_plan=plan_parameter_shapes(configuration_record.model_configuration),
    )
    provider._initialization_record()
    return provider


__all__ = ["OptimizerResetAuthority", "canonical_optimizer_reset_material_provider"]
