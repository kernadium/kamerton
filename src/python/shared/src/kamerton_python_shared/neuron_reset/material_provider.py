"""One authenticated host reset-material provider using the existing Python-family RNG owner."""

import hashlib
import io
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import BinaryIO

from kamerton_canonical.configuration import ConfigurationRecord, plan_parameter_shapes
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
from kamerton_canonical.runner.protocol.initialization_record import InitializationRecord
from kamerton_python_shared.configuration.identity_metadata import require_lower_sha256
from kamerton_python_shared.configuration.metadata import ModelDimensions
from kamerton_python_shared.initialization.values import (
    HostResetCoordinate,
    HostResetParameter,
    materialize_host_reset_parameters,
)
from kamerton_python_shared.neuron_reset.material import intermediate_cohort_ordinal


def snapshot_reset_material_provider[Configuration](
    configuration: Configuration,
    initialization_record: InitializationRecord,
    configuration_readers: tuple[
        Callable[[Configuration], bytes],
        Callable[[bytes, str], ConfigurationRecord],
    ],
    lineage_reader: Callable[
        [ConfigurationRecord, InitializationRecord], tuple[InitializationRecord, str]
    ],
    *,
    require_optimizer_configuration: bool,
) -> AuthenticatedResetMaterialProvider:
    """Reauthenticate native configuration and lineage before constructing the existing provider."""

    serialize, reparse = configuration_readers
    payload = serialize(configuration)
    digest = hashlib.sha256(payload).hexdigest()
    admitted = reparse(payload, digest)
    # python_iree's existing adapter rejects graph-only configuration before its lineage reader.
    if require_optimizer_configuration and admitted.optimizer_configuration is None:
        raise ValueError("optimizer reset requires an optimizer configuration")
    record, record_digest = lineage_reader(admitted, initialization_record)
    return AuthenticatedResetMaterialProvider(admitted, digest, record, record_digest)


@dataclass(slots=True)
class ResetPayloadByteSource:
    payload: bytes
    _closed: bool = False

    @property
    def byte_count(self) -> int:
        return len(self.payload)

    def open_source(self) -> BinaryIO:
        if self._closed:
            raise ValueError("reset payload source is closed")
        return io.BytesIO(self.payload)

    def close(self) -> None:
        self._closed = True
        self.payload = b""


def _coordinates(
    selections: tuple[OptimizerResetSelection, ...], model: ModelDimensions
) -> tuple[HostResetCoordinate, ...]:
    if type(selections) is not tuple or not selections:
        raise ValueError("reset selections must be a nonempty tuple")
    coordinates: list[HostResetCoordinate] = []
    for selection in selections:
        if type(selection) is not OptimizerResetSelection:
            raise ValueError("reset selection must be exact")
        block, index = selection.block_number, selection.intermediate_index
        if (
            type(block) is not int
            or not 0 <= block < model.block_count
            or type(index) is not int
            or not 0 <= index < model.intermediate_width
            or type(selection.update_cohort_ordinal) is not int
            or selection.update_cohort_ordinal != intermediate_cohort_ordinal(model, block, index)
        ):
            raise ValueError("reset selection is outside its GRAPH-001 cohort")
        if coordinates and (block, index) <= (
            coordinates[-1].block_number,
            coordinates[-1].intermediate_index,
        ):
            raise ValueError("reset selections must be numerically sorted and unique")
        coordinates.append(HostResetCoordinate(block, index, selection.neuron_reset_generation))
    return tuple(coordinates)


def _tensor(
    parameter: HostResetParameter, sources: list[ResetPayloadByteSource]
) -> OptimizerResetTensorMaterial:
    schedule = parameter.schedule
    source = ResetPayloadByteSource(parameter.payload_bytes)
    sources.append(source)
    return OptimizerResetTensorMaterial(
        parameter_name=schedule.descriptor.name.canonical_name,
        axis=schedule.axis,
        fixed_index=schedule.fixed_index,
        extent=len(schedule.counters),
        element_count=len(schedule.counters),
        little_endian_fp32_source=source,
        payload_sha256=hashlib.sha256(parameter.payload_bytes).hexdigest(),
    )


@dataclass(frozen=True, slots=True)
class AuthenticatedResetMaterialProvider:
    configuration: ConfigurationRecord
    configuration_sha256: str
    initialization_record: InitializationRecord
    initialization_sha256: str

    def _authenticate(self, value: OptimizerResetMaterialRequest) -> OptimizerResetMaterialRequest:
        if type(value) is not OptimizerResetMaterialRequest:
            raise ValueError("reset material request must be exact")
        request = replace(value)
        require_lower_sha256(
            request.current_parameter_generation_id,
            ValueError,
            "reset material request differs from authenticated authority",
        )
        if (
            request.configuration_identity != OPTIMIZER_RESET_CONFIGURATION_IDENTITY
            or request.configuration_digest != self.configuration_sha256
            or request.initialization_lineage_identity_sha256 != self.initialization_sha256
            or request.parameter_seed_identity != self.initialization_record.parameter_seed
            or type(request.prng_semantics_id) is not str
            or request.prng_semantics_id != optimizer_reset_prng_semantics_id()
        ):
            raise ValueError("reset material request differs from authenticated authority")
        return request

    def materialize_reset_material(
        self, request: OptimizerResetMaterialRequest
    ) -> OptimizerResetMaterialResult:
        captured = self._authenticate(request)
        model = self.configuration.model_configuration
        coordinates = _coordinates(captured.selections, model)
        materials = materialize_host_reset_parameters(
            model,
            plan_parameter_shapes(model),
            int(self.initialization_record.parameter_seed, 16),
            coordinates,
        )
        sources: list[ResetPayloadByteSource] = []
        try:
            slices = tuple(
                OptimizerResetSliceMaterial(
                    selection=selection,
                    up_projection_row=_tensor(material[0], sources),
                    gate_projection_row=_tensor(material[1], sources),
                    down_projection_column=_tensor(material[2], sources),
                )
                for selection, material in zip(captured.selections, materials, strict=True)
            )
            return OptimizerResetMaterialResult(
                request=captured,
                provider_identity=OPTIMIZER_RESET_PROVIDER_IDENTITY,
                seed_identity=captured.parameter_seed_identity,
                route_identity=OPTIMIZER_RESET_ROUTE_IDENTITY,
                initialization_lineage_identity_sha256=captured.initialization_lineage_identity_sha256,
                slices=slices,
            )
        except BaseException:
            for source in sources:
                source.close()
            raise
