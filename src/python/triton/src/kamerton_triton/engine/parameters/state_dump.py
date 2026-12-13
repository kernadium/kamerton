"""Failure-atomic canonical TensorPack publication of one stable parameter snapshot."""

from __future__ import annotations

import hashlib
import os
import struct
from typing import Never

from kamerton_python_shared.initialization.values import HostParameter as _HostParameter

from kamerton_triton.configuration import AdmittedConfiguration, ParameterShapePlan
from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.tensorpack import (
    ResourceBudget,
    TensorPackFormatError,
    TensorRecord,
    encode,
    write_tensor_pack,
)

from .._configuration import ConfigurationAuthenticationError, reauthenticate_configuration
from .._owned_tensor import BorrowedTensorEpoch, BorrowedTensorMutationError, EngineDeviceOperations
from ..errors import (
    EngineStateDumpError,
    EngineStateDumpErrorCode,
    EngineStateLoadError,
    EngineStateLoadErrorCode,
    ParameterInitializationError,
    ParameterInitializationErrorCode,
)
from .initialization import (
    _parameter_fingerprint,
    _require_representable_plan,
)
from .parameter_registry import (
    ParameterRegistry,
    ParameterRegistryAuthenticationError,
    reauthenticate_parameter_registry,
)
from .state import EngineStateArtifact, _physical_plan, _resource_budget

_FP32_BYTE_COUNT = 4
_FP32_EXPONENT_MASK = 0x7F80_0000


def _refuse(code: EngineStateDumpErrorCode, message: str) -> Never:
    raise EngineStateDumpError(code, message)


def _plan(configuration: AdmittedConfiguration) -> ParameterShapePlan:
    try:
        return _require_representable_plan(configuration.model_configuration)
    except ParameterInitializationError as error:
        code = (
            EngineStateDumpErrorCode.ALLOCATION_FAILED
            if error.code is ParameterInitializationErrorCode.ALLOCATION_FAILED
            else EngineStateDumpErrorCode.EXTENT_UNREPRESENTABLE
        )
        raise EngineStateDumpError(
            code, "engine-state parameter plan is not representable"
        ) from error


def _views(plan: ParameterShapePlan, parameters: ParameterRegistry) -> tuple[TensorView, ...]:
    try:
        return reauthenticate_parameter_registry(parameters, plan)
    except (ParameterRegistryAuthenticationError, TypeError, ValueError) as error:
        raise EngineStateDumpError(
            EngineStateDumpErrorCode.INVALID_PARAMETER_REGISTRY,
            "engine.dump_state parameter registry differs from the configuration-owned plan",
        ) from error


def _payload(
    view: TensorView,
    parameter_name: str,
    element_count: int,
    operations: EngineDeviceOperations,
) -> bytes:
    try:
        payload = bytearray(element_count * _FP32_BYTE_COUNT)
        observed_count = 0
        for element_index, value_bits in enumerate(operations.iter_tensor_payload_bits(view)):
            if value_bits & _FP32_EXPONENT_MASK == _FP32_EXPONENT_MASK:
                _refuse(
                    EngineStateDumpErrorCode.NONFINITE_VALUE,
                    f"engine parameter {parameter_name} contains a nonfinite value",
                )
            struct.pack_into("<I", payload, element_index * _FP32_BYTE_COUNT, value_bits)
            observed_count += 1
        if observed_count != element_count:
            _refuse(
                EngineStateDumpErrorCode.INVALID_PARAMETER_REGISTRY,
                f"engine parameter {parameter_name} payload extent changed during capture",
            )
        return bytes(payload)
    except EngineStateDumpError:
        raise
    except MemoryError as error:
        raise EngineStateDumpError(
            EngineStateDumpErrorCode.ALLOCATION_FAILED,
            f"engine parameter {parameter_name} host snapshot allocation failed",
        ) from error
    except (AttributeError, RuntimeError, TypeError, ValueError, struct.error) as error:
        raise EngineStateDumpError(
            EngineStateDumpErrorCode.INVALID_PARAMETER_REGISTRY,
            f"engine parameter {parameter_name} could not be captured exactly",
        ) from error


def _snapshot(
    plan: ParameterShapePlan,
    parameters: ParameterRegistry,
) -> tuple[tuple[_HostParameter, ...], str]:
    views = _views(plan, parameters)
    operations = parameters.device_operations
    try:
        epoch = BorrowedTensorEpoch.capture(views, operations)
        host_parameters = tuple(
            _HostParameter(
                descriptor,
                _payload(
                    view,
                    descriptor.name.canonical_name,
                    descriptor.shape.checked_element_count,
                    operations,
                ),
            )
            for descriptor, view in zip(plan, views, strict=True)
        )
        epoch.require_unchanged()
    except EngineStateDumpError:
        raise
    except BorrowedTensorMutationError as error:
        raise EngineStateDumpError(
            EngineStateDumpErrorCode.BORROWED_VALUE_CHANGED,
            "engine parameters changed during the private dump snapshot",
        ) from error
    except MemoryError as error:
        raise EngineStateDumpError(
            EngineStateDumpErrorCode.ALLOCATION_FAILED,
            "complete engine-state host snapshot allocation failed",
        ) from error
    try:
        parameter_fingerprint = _parameter_fingerprint(host_parameters)
    except ParameterInitializationError as error:
        raise EngineStateDumpError(
            EngineStateDumpErrorCode.ALLOCATION_FAILED,
            "engine-state parameter generation calculation failed",
        ) from error
    return host_parameters, parameter_fingerprint


def _records(parameters: tuple[_HostParameter, ...]) -> tuple[TensorRecord, ...]:
    try:
        return tuple(
            TensorRecord(
                parameter.descriptor.name.canonical_name,
                ElementDataType.FP32,
                parameter.descriptor.shape.dimensions,
                parameter.payload_bytes,
            )
            for parameter in parameters
        )
    except MemoryError as error:
        raise EngineStateDumpError(
            EngineStateDumpErrorCode.ALLOCATION_FAILED,
            "engine-state TensorPack record allocation failed",
        ) from error
    except TensorPackFormatError as error:
        raise EngineStateDumpError(
            EngineStateDumpErrorCode.INVALID_PARAMETER_REGISTRY,
            "engine-state snapshot could not form canonical TensorPack records",
        ) from error


def _authenticated_records(
    configuration: AdmittedConfiguration,
    parameters: ParameterRegistry,
) -> tuple[tuple[TensorRecord, ...], ResourceBudget, str]:
    """Capture the same stable authenticated parameter records for native serialization."""

    try:
        admitted = reauthenticate_configuration(configuration)
    except ConfigurationAuthenticationError as error:
        raise EngineStateDumpError(
            EngineStateDumpErrorCode.INVALID_CONFIGURATION,
            "engine.dump_state could not reauthenticate the configuration",
        ) from error
    plan = _plan(admitted)
    host_parameters, parameter_fingerprint = _snapshot(plan, parameters)
    try:
        physical_plan = _physical_plan(plan)
        budget = _resource_budget(physical_plan)
    except EngineStateLoadError as error:
        code = (
            EngineStateDumpErrorCode.ALLOCATION_FAILED
            if error.code is EngineStateLoadErrorCode.ALLOCATION_FAILED
            else EngineStateDumpErrorCode.EXTENT_UNREPRESENTABLE
        )
        raise EngineStateDumpError(
            code, "engine-state TensorPack extent is not representable"
        ) from error
    return _records(host_parameters), budget, parameter_fingerprint


def capture_state(
    configuration: AdmittedConfiguration, parameters: ParameterRegistry
) -> tuple[bytes, EngineStateArtifact]:
    """Return complete private TensorPack bytes without publishing a partial process output."""

    records, budget, fingerprint = _authenticated_records(configuration, parameters)
    payload = encode(records, budget)
    return payload, EngineStateArtifact(
        len(payload),
        hashlib.sha256(payload).hexdigest(),
        parameters.parameter_generation_id,
        fingerprint,
    )


def dump_state(
    configuration: AdmittedConfiguration,
    parameters: ParameterRegistry,
    destination: str | os.PathLike[str],
) -> EngineStateArtifact:
    """Snapshot and create-once publish one canonical parameter TensorPack artifact."""

    records, budget, parameter_fingerprint = _authenticated_records(configuration, parameters)
    try:
        digest = write_tensor_pack(records, destination, budget)
        return EngineStateArtifact(
            budget.maximum_file_bytes,
            digest,
            parameters.parameter_generation_id,
            parameter_fingerprint,
        )
    except TensorPackFormatError as error:
        raise EngineStateDumpError(
            EngineStateDumpErrorCode.TENSORPACK_PUBLICATION_FAILED,
            "engine.dump_state could not publish the complete TensorPack artifact",
        ) from error
