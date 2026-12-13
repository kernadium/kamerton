"""Authenticated atomic TensorPack loading of one complete GPU parameter generation."""

from __future__ import annotations

import hmac
import struct
from collections.abc import Buffer
from dataclasses import dataclass
from functools import partial
from typing import BinaryIO, Never, final

from kamerton_canonical.tensorpack import tensorpack_extent
from kamerton_python_shared.configuration.identity_metadata import (
    require_parameter_artifact_identity,
)
from kamerton_python_shared.data_type.storage import SourceSnapshotFailure
from kamerton_python_shared.initialization.values import HostParameter as _HostParameter
from kamerton_python_shared.parameters.artifact_records import (
    EngineStateLoadFields,
    ParameterArtifactSnapshot,
)
from kamerton_python_shared.parameters.registry_storage import parameter_physical_plan

from kamerton_triton.configuration import (
    AdmittedConfiguration,
    ParameterShapeDescriptor,
    ParameterShapePlan,
)
from kamerton_triton.data_type import ElementDataType, TensorViewError
from kamerton_triton.tensorpack import (
    ResourceBudget,
    TensorPackFormatError,
    TensorRecord,
    read_tensor_pack,
)

from .._configuration import ConfigurationAuthenticationError, reauthenticate_configuration
from .._materialization_capacity import require_parameter_capacity
from .._owned_tensor import EngineDevice
from ..errors import (
    EngineStateLoadError,
    EngineStateLoadErrorCode,
    ParameterInitializationError,
    ParameterInitializationErrorCode,
)
from .initialization import (
    _materialize_gpu_views,
    _parameter_fingerprint,
    _reauthenticate_device_anchor,
    _require_representable_plan,
)
from .parameter_registry import ParameterRegistry

_FP32_BYTE_COUNT = 4
_FP32_EXPONENT_MASK = 0x7F80_0000


@dataclass(frozen=True, slots=True)
class EngineStateArtifact:
    """Authenticated external identity of one canonical parameter TensorPack."""

    byte_count: int
    sha256: str
    parameter_generation_id: str
    parameter_fingerprint: str

    def __post_init__(self) -> None:
        require_parameter_artifact_identity(
            self.byte_count,
            (self.sha256, self.parameter_generation_id, self.parameter_fingerprint),
            (
                "engine-state byte_count must be a positive unsigned-64 value",
                "engine-state sha256 must be lowercase SHA-256",
                "engine-state parameter_generation_id must be lowercase SHA-256",
                "engine-state parameter_fingerprint must be lowercase SHA-256",
            ),
        )


@final
class EngineStateLoadResult(EngineStateLoadFields[ParameterRegistry, EngineStateArtifact]):
    """One complete private parameter candidate and its authenticated artifact."""

    __slots__ = ("_artifact", "_parameters")
    _artifact: EngineStateArtifact
    _parameters: ParameterRegistry
    _immutability_message = "EngineStateLoadResult is immutable"
    _parameter_type = ParameterRegistry
    _artifact_type = EngineStateArtifact
    _construction_message = "EngineStateLoadResult values are created only by engine.load_state"
    _boundary_message = "engine-state result requires exact engine-owned values"
    _generation_message = "loaded parameters differ from the authenticated artifact"


def _refuse(code: EngineStateLoadErrorCode, message: str) -> Never:
    raise EngineStateLoadError(code, message)


def _snapshot_artifact(artifact: EngineStateArtifact) -> EngineStateArtifact:
    # Unlike JAX, this native read stage leaves MemoryError to its outer load boundary.
    return ParameterArtifactSnapshot(
        EngineStateArtifact,
        lambda captured: captured.parameter_fingerprint,
        EngineStateArtifact,
        partial(EngineStateLoadError, EngineStateLoadErrorCode.INVALID_ARTIFACT),
        "engine.load_state requires an exact EngineStateArtifact",
        (
            SourceSnapshotFailure(
                (AttributeError, TypeError, ValueError),
                partial(EngineStateLoadError, EngineStateLoadErrorCode.INVALID_ARTIFACT),
                "engine.load_state could not reauthenticate the artifact identity",
            ),
        ),
    ).capture(artifact)


def _physical_plan(plan: ParameterShapePlan) -> tuple[tuple[int, ParameterShapeDescriptor], ...]:
    return parameter_physical_plan(
        plan, partial(EngineStateLoadError, EngineStateLoadErrorCode.ALLOCATION_FAILED)
    )


def _resource_budget(
    physical_plan: tuple[tuple[int, ParameterShapeDescriptor], ...],
) -> ResourceBudget:
    try:
        file_bytes, tensor_count, payload_bytes = tensorpack_extent(
            (descriptor.name.canonical_name, _FP32_BYTE_COUNT, descriptor.shape.dimensions)
            for _logical_index, descriptor in physical_plan
        )
        return ResourceBudget(file_bytes, tensor_count, payload_bytes)
    except (MemoryError, TensorPackFormatError, ValueError) as error:
        raise EngineStateLoadError(
            EngineStateLoadErrorCode.EXTENT_UNREPRESENTABLE,
            "engine-state TensorPack extent is not representable",
        ) from error


def _require_descriptor(
    descriptor: ParameterShapeDescriptor,
    record_name: str,
    record_data_type: ElementDataType,
    record_shape: tuple[int, ...],
) -> None:
    if (
        record_name != descriptor.name.canonical_name
        or record_data_type is not ElementDataType.FP32
        or record_shape != descriptor.shape.dimensions
    ):
        _refuse(
            EngineStateLoadErrorCode.INVENTORY_MISMATCH,
            "engine-state TensorPack name, dtype, shape, or order differs from its plan",
        )


def _require_finite(payload: bytes, parameter_name: str) -> None:
    if any(
        value_bits & _FP32_EXPONENT_MASK == _FP32_EXPONENT_MASK
        for (value_bits,) in struct.iter_unpack("<I", payload)
    ):
        _refuse(
            EngineStateLoadErrorCode.NONFINITE_VALUE,
            f"loaded engine parameter {parameter_name} contains a nonfinite value",
        )


def _host_parameters(
    plan: ParameterShapePlan,
    physical_plan: tuple[tuple[int, ParameterShapeDescriptor], ...],
    records: tuple[TensorRecord, ...],
) -> tuple[_HostParameter, ...]:
    if len(records) != len(physical_plan):
        _refuse(
            EngineStateLoadErrorCode.INVENTORY_MISMATCH,
            "engine-state TensorPack parameter inventory is incomplete or unexpected",
        )
    try:
        candidates: list[_HostParameter | None] = [None] * len(plan)
        for record, (logical_index, descriptor) in zip(records, physical_plan, strict=True):
            _require_descriptor(
                descriptor,
                record.name,
                record.element_data_type,
                record.shape,
            )
            _require_finite(record.payload, descriptor.name.canonical_name)
            candidates[logical_index] = _HostParameter(descriptor, record.payload)
        complete = tuple(candidate for candidate in candidates if candidate is not None)
    except EngineStateLoadError:
        raise
    except MemoryError as error:
        raise EngineStateLoadError(
            EngineStateLoadErrorCode.ALLOCATION_FAILED,
            "engine-state host parameter candidate allocation failed",
        ) from error
    except (AttributeError, TypeError, ValueError) as error:
        raise EngineStateLoadError(
            EngineStateLoadErrorCode.INVENTORY_MISMATCH,
            "engine-state TensorPack inventory authentication failed",
        ) from error
    if len(complete) != len(plan):
        _refuse(
            EngineStateLoadErrorCode.INVENTORY_MISMATCH,
            "engine-state TensorPack did not fill the complete parameter plan",
        )
    return complete


def _map_materialization_error(error: ParameterInitializationError) -> EngineStateLoadError:
    if error.code is ParameterInitializationErrorCode.ALLOCATION_FAILED:
        code = EngineStateLoadErrorCode.ALLOCATION_FAILED
    elif error.code is ParameterInitializationErrorCode.EXTENT_UNREPRESENTABLE:
        code = EngineStateLoadErrorCode.EXTENT_UNREPRESENTABLE
    elif error.code is ParameterInitializationErrorCode.GPU_DEVICE_UNAVAILABLE:
        code = EngineStateLoadErrorCode.GPU_DEVICE_UNAVAILABLE
    elif error.code is ParameterInitializationErrorCode.DEVICE_ANCHOR_AUTHENTICATION_FAILED:
        code = EngineStateLoadErrorCode.DEVICE_ANCHOR_AUTHENTICATION_FAILED
    else:
        code = EngineStateLoadErrorCode.RESULT_PUBLICATION_FAILED
    message = (
        f"engine.load_state could not publish its GPU candidate: {error}"
        if code is EngineStateLoadErrorCode.ALLOCATION_FAILED
        else "engine.load_state could not publish its GPU candidate"
    )
    return EngineStateLoadError(code, message)


def load_state(
    configuration: AdmittedConfiguration,
    source: Buffer | BinaryIO,
    artifact: EngineStateArtifact,
    device: EngineDevice,
) -> EngineStateLoadResult:
    """Authenticate, materialize, and atomically publish one loaded GPU parameter generation."""

    try:
        admitted = reauthenticate_configuration(configuration)
    except ConfigurationAuthenticationError as error:
        raise EngineStateLoadError(
            EngineStateLoadErrorCode.INVALID_CONFIGURATION,
            "engine.load_state could not reauthenticate the configuration",
        ) from error
    authenticated_artifact = _snapshot_artifact(artifact)
    try:
        _reauthenticate_device_anchor(device)
        plan = _require_representable_plan(admitted.model_configuration)
        require_parameter_capacity(admitted.model_configuration, device)
    except ParameterInitializationError as error:
        raise _map_materialization_error(error) from error
    physical_plan = _physical_plan(plan)
    budget = _resource_budget(physical_plan)
    if authenticated_artifact.byte_count != budget.maximum_file_bytes:
        _refuse(
            EngineStateLoadErrorCode.INVALID_ARTIFACT,
            "engine-state byte_count differs from the configuration-owned inventory",
        )
    try:
        tensor_pack = read_tensor_pack(source, authenticated_artifact.sha256, budget)
    except TensorPackFormatError as error:
        raise EngineStateLoadError(
            EngineStateLoadErrorCode.TENSORPACK_AUTHENTICATION_FAILED,
            "engine.load_state could not authenticate the TensorPack source",
        ) from error
    host_parameters = _host_parameters(plan, physical_plan, tensor_pack.records)
    try:
        parameter_fingerprint = _parameter_fingerprint(host_parameters)
    except ParameterInitializationError as error:
        raise _map_materialization_error(error) from error
    if not hmac.compare_digest(
        parameter_fingerprint,
        authenticated_artifact.parameter_fingerprint,
    ):
        _refuse(
            EngineStateLoadErrorCode.PARAMETER_FINGERPRINT_MISMATCH,
            "loaded bytes do not match the declared parameter fingerprint",
        )
    try:
        views = _materialize_gpu_views(host_parameters, device)
        parameters = ParameterRegistry._create(
            plan,
            views,
            authenticated_artifact.parameter_generation_id,
            device,
        )
        return EngineStateLoadResult._create(parameters, authenticated_artifact)
    except ParameterInitializationError as error:
        raise _map_materialization_error(error) from error
    except MemoryError as error:
        raise EngineStateLoadError(
            EngineStateLoadErrorCode.ALLOCATION_FAILED,
            "engine.load_state result allocation failed",
        ) from error
    except (AttributeError, TypeError, TensorViewError, ValueError) as error:
        raise EngineStateLoadError(
            EngineStateLoadErrorCode.RESULT_PUBLICATION_FAILED,
            "engine.load_state could not authenticate its complete result",
        ) from error


def authenticate_graph_parameters(
    configuration: AdmittedConfiguration, payload: bytes, expected_sha256: str
) -> EngineStateArtifact:
    """Authenticate bare parameters and derive only their graph-capture generation.

    PROTOCOL-001 permits the byte fingerprint convention only without a producer report.
    This method cannot adopt or claim a later optimizer transaction generation.
    """

    admitted = reauthenticate_configuration(configuration)
    plan = _require_representable_plan(admitted.model_configuration)
    physical_plan = _physical_plan(plan)
    budget = _resource_budget(physical_plan)
    if type(payload) is not bytes or len(payload) != budget.maximum_file_bytes:
        _refuse(EngineStateLoadErrorCode.INVALID_ARTIFACT, "graph parameter extent differs")
    tensor_pack = read_tensor_pack(payload, expected_sha256, budget)
    host_parameters = _host_parameters(plan, physical_plan, tensor_pack.records)
    fingerprint = _parameter_fingerprint(host_parameters)
    return EngineStateArtifact(len(payload), expected_sha256, fingerprint, fingerprint)
