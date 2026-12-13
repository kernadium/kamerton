"""Authenticated atomic TensorPack loading of one complete JAX parameter generation."""

from __future__ import annotations

import hmac
from functools import partial
from typing import BinaryIO, Never, cast

import numpy as np
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_python_shared.data_type.storage import SourceSnapshotFailure
from kamerton_python_shared.initialization.values import HostParameter, parameter_fingerprint
from kamerton_python_shared.parameters.artifact_records import ParameterArtifactSnapshot
from kamerton_python_shared.parameters.registry_storage import parameter_physical_plan

from kamerton_jax.configuration import (
    ConfigurationRecord,
    ParameterShapeDescriptor,
    ParameterShapePlan,
)
from kamerton_jax.data_type import TensorView, TensorViewError
from kamerton_jax.tensorpack import (
    TensorDType,
    TensorPackFormatError,
    TensorPackResourceBudget,
    TensorRecord,
    read_tensor_pack,
)

from .._configuration import ConfigurationAuthenticationError, reauthenticate_configuration
from ..errors import (
    EngineStateLoadError,
    EngineStateLoadErrorCode,
    ParameterInitializationError,
    ParameterInitializationErrorCode,
)
from .initialization import (
    _materialize_device_views,
    _reauthenticate_device_anchor,
    _require_representable_plan,
)
from .parameter_registry import ParameterRegistry
from .state import EngineStateArtifact, EngineStateLoadResult


def _refuse(code: EngineStateLoadErrorCode, message: str) -> Never:
    raise EngineStateLoadError(code, message)


def _parameter_plan(configuration: ConfigurationRecord) -> ParameterShapePlan:
    try:
        admitted, _configuration_identity = reauthenticate_configuration(configuration)
        return _require_representable_plan(admitted.model_configuration)
    except ConfigurationAuthenticationError as error:
        raise EngineStateLoadError(
            EngineStateLoadErrorCode.INVALID_CONFIGURATION,
            "engine.load_state could not reauthenticate the configuration",
        ) from error
    except MemoryError as error:
        raise EngineStateLoadError(
            EngineStateLoadErrorCode.ALLOCATION_FAILED,
            "engine-state parameter plan allocation failed",
        ) from error
    except ParameterInitializationError as error:
        raise _map_initialization_error(error) from error


def _snapshot_artifact(artifact: EngineStateArtifact) -> EngineStateArtifact:
    return ParameterArtifactSnapshot(
        EngineStateArtifact,
        lambda captured: captured.parameter_fingerprint,
        lambda count, sha256, generation, fingerprint: EngineStateArtifact(
            byte_count=count,
            sha256=sha256,
            parameter_generation_id=generation,
            parameter_fingerprint=fingerprint,
        ),
        partial(EngineStateLoadError, EngineStateLoadErrorCode.INVALID_ARTIFACT),
        "engine.load_state requires an exact EngineStateArtifact",
        (
            SourceSnapshotFailure(
                (MemoryError,),
                partial(EngineStateLoadError, EngineStateLoadErrorCode.ALLOCATION_FAILED),
                "engine-state artifact snapshot allocation failed",
            ),
            SourceSnapshotFailure(
                (AttributeError, TypeError, ValueError),
                partial(EngineStateLoadError, EngineStateLoadErrorCode.INVALID_ARTIFACT),
                "engine.load_state could not reauthenticate the artifact identity",
            ),
        ),
    ).capture(artifact)


def _authenticate_anchor(device_anchor: TensorView) -> None:
    try:
        _reauthenticate_device_anchor(device_anchor)
    except ParameterInitializationError as error:
        raise _map_initialization_error(error) from error


def _read_records(
    source: BinaryIO,
    artifact: EngineStateArtifact,
    resource_budget: TensorPackResourceBudget,
) -> tuple[TensorRecord, ...]:
    try:
        return read_tensor_pack(
            source,
            expected_file_byte_count=artifact.byte_count,
            expected_sha256=artifact.sha256,
            resource_budget=resource_budget,
        )
    except MemoryError as error:
        raise EngineStateLoadError(
            EngineStateLoadErrorCode.ALLOCATION_FAILED,
            "engine-state TensorPack authentication allocation failed",
        ) from error
    except (
        AttributeError,
        CanonicalReferenceError,
        OSError,
        RuntimeError,
        TensorPackFormatError,
        TypeError,
        ValueError,
    ) as error:
        raise EngineStateLoadError(
            EngineStateLoadErrorCode.TENSORPACK_AUTHENTICATION_FAILED,
            "engine.load_state could not authenticate the complete TensorPack source",
        ) from error


def _physical_plan(plan: ParameterShapePlan) -> tuple[tuple[int, ParameterShapeDescriptor], ...]:
    return parameter_physical_plan(
        plan, partial(EngineStateLoadError, EngineStateLoadErrorCode.ALLOCATION_FAILED)
    )


def _require_record(record: TensorRecord, descriptor: ParameterShapeDescriptor) -> None:
    name = descriptor.name.canonical_name
    if (
        type(record) is not TensorRecord
        or record.name != name
        or record.dtype is not TensorDType.FP32
        or record.shape != descriptor.shape.dimensions
    ):
        _refuse(
            EngineStateLoadErrorCode.INVENTORY_MISMATCH,
            "engine-state TensorPack name, dtype, shape, or order differs from its plan",
        )
    try:
        value = np.frombuffer(record.payload, dtype="<f4").reshape(descriptor.shape.dimensions)
        if not bool(np.isfinite(value).all()):
            _refuse(
                EngineStateLoadErrorCode.NONFINITE_VALUE,
                f"loaded engine parameter {name} contains a nonfinite value",
            )
    except EngineStateLoadError:
        raise
    except MemoryError as error:
        raise EngineStateLoadError(
            EngineStateLoadErrorCode.ALLOCATION_FAILED,
            f"engine-state host parameter {name} allocation failed",
        ) from error
    except (AttributeError, TypeError, ValueError) as error:
        raise EngineStateLoadError(
            EngineStateLoadErrorCode.INVENTORY_MISMATCH,
            f"engine-state host parameter {name} could not be authenticated",
        ) from error


def _host_parameters(
    plan: ParameterShapePlan,
    records: tuple[TensorRecord, ...],
) -> tuple[HostParameter, ...]:
    physical_plan = _physical_plan(plan)
    if len(records) != len(physical_plan):
        _refuse(
            EngineStateLoadErrorCode.INVENTORY_MISMATCH,
            "engine-state TensorPack parameter inventory is incomplete or unexpected",
        )
    try:
        candidates: list[HostParameter | None] = [None] * len(plan)
        for record, (logical_index, descriptor) in zip(records, physical_plan, strict=True):
            _require_record(record, descriptor)
            candidates[logical_index] = HostParameter(descriptor, record.payload)
        if any(candidate is None for candidate in candidates):
            _refuse(
                EngineStateLoadErrorCode.INVENTORY_MISMATCH,
                "engine-state TensorPack did not fill the complete parameter plan",
            )
        return tuple(cast(HostParameter, candidate) for candidate in candidates)
    except EngineStateLoadError:
        raise
    except MemoryError as error:
        raise EngineStateLoadError(
            EngineStateLoadErrorCode.ALLOCATION_FAILED,
            "engine-state host parameter inventory allocation failed",
        ) from error
    except (AttributeError, TypeError, ValueError) as error:
        raise EngineStateLoadError(
            EngineStateLoadErrorCode.INVENTORY_MISMATCH,
            "engine-state TensorPack inventory authentication failed",
        ) from error


def _generation_id(parameters: tuple[HostParameter, ...]) -> str:
    try:
        return parameter_fingerprint(parameters)
    except MemoryError as error:
        raise EngineStateLoadError(
            EngineStateLoadErrorCode.ALLOCATION_FAILED,
            "engine-state parameter identity allocation failed",
        ) from error
    except (CanonicalReferenceError, TypeError, ValueError) as error:
        raise EngineStateLoadError(
            EngineStateLoadErrorCode.INVENTORY_MISMATCH,
            "engine-state parameter identity could not be authenticated",
        ) from error


def _map_initialization_error(error: ParameterInitializationError) -> EngineStateLoadError:
    code_by_initialization = {
        ParameterInitializationErrorCode.DEVICE_ANCHOR_AUTHENTICATION_FAILED: (
            EngineStateLoadErrorCode.DEVICE_ANCHOR_AUTHENTICATION_FAILED
        ),
        ParameterInitializationErrorCode.GPU_DEVICE_UNAVAILABLE: (
            EngineStateLoadErrorCode.GPU_DEVICE_UNAVAILABLE
        ),
        ParameterInitializationErrorCode.CPU_DEVICE_UNAVAILABLE: (
            EngineStateLoadErrorCode.CPU_DEVICE_UNAVAILABLE
        ),
        ParameterInitializationErrorCode.EXTENT_UNREPRESENTABLE: (
            EngineStateLoadErrorCode.EXTENT_UNREPRESENTABLE
        ),
        ParameterInitializationErrorCode.ALLOCATION_FAILED: (
            EngineStateLoadErrorCode.ALLOCATION_FAILED
        ),
    }
    code = code_by_initialization.get(
        error.code,
        EngineStateLoadErrorCode.RESULT_PUBLICATION_FAILED,
    )
    return EngineStateLoadError(code, "engine.load_state could not publish its JAX candidate")


def _publish_parameters(
    host_parameters: tuple[HostParameter, ...],
    plan: ParameterShapePlan,
    generation_id: str,
    artifact: EngineStateArtifact,
    device_anchor: TensorView,
) -> EngineStateLoadResult:
    try:
        views = _materialize_device_views(host_parameters, plan, device_anchor)
        parameters = ParameterRegistry._create(plan, views, generation_id, device_anchor)
        return EngineStateLoadResult._create(parameters, artifact)
    except ParameterInitializationError as error:
        raise _map_initialization_error(error) from error
    except MemoryError as error:
        raise EngineStateLoadError(
            EngineStateLoadErrorCode.ALLOCATION_FAILED,
            "engine.load_state result allocation failed",
        ) from error
    except (AttributeError, RuntimeError, TensorViewError, TypeError, ValueError) as error:
        raise EngineStateLoadError(
            EngineStateLoadErrorCode.RESULT_PUBLICATION_FAILED,
            "engine.load_state could not authenticate its complete result",
        ) from error


def load_state(
    configuration: ConfigurationRecord,
    source: BinaryIO,
    artifact: EngineStateArtifact,
    device_anchor: TensorView,
    *,
    resource_budget: TensorPackResourceBudget,
) -> EngineStateLoadResult:
    """Privately authenticate and materialize one parameter-only state candidate."""

    plan = _parameter_plan(configuration)
    authenticated_artifact = _snapshot_artifact(artifact)
    _authenticate_anchor(device_anchor)
    records = _read_records(source, authenticated_artifact, resource_budget)
    host_parameters = _host_parameters(plan, records)
    fingerprint = _generation_id(host_parameters)
    if not hmac.compare_digest(fingerprint, authenticated_artifact.parameter_fingerprint):
        _refuse(
            EngineStateLoadErrorCode.PARAMETER_FINGERPRINT_MISMATCH,
            "loaded bytes do not match the declared parameter fingerprint",
        )
    return _publish_parameters(
        host_parameters,
        plan,
        authenticated_artifact.parameter_generation_id,
        authenticated_artifact,
        device_anchor,
    )
