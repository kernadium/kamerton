"""Failure-atomic TensorPack publication of one authenticated JAX parameter generation."""

from __future__ import annotations

from functools import partial

import numpy as np
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_python_shared.initialization.values import HostParameter, parameter_fingerprint
from kamerton_python_shared.parameters.artifact_records import (
    ParameterArtifactPublishingSink,
    ParameterHostCapture,
    captured_parameter_record_sources,
)
from numpy.typing import NDArray

from kamerton_jax.configuration import (
    ConfigurationRecord,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_jax.data_type import TensorView, TensorViewError
from kamerton_jax.kernels.storage_port import tensor_storage_operations
from kamerton_jax.tensorpack import (
    TensorPackFormatError,
    TensorPackResourceBudget,
    TensorPackStagedSink,
    TensorPackWriteReceipt,
    TensorRecordSource,
    write_tensor_pack,
)

from .._configuration import ConfigurationAuthenticationError, reauthenticate_configuration
from ..errors import EngineStateDumpError, EngineStateDumpErrorCode
from .parameter_registry import (
    ParameterGenerationAuthenticationError,
    ParameterRegistry,
    ParameterRegistryAuthenticationError,
    reauthenticate_parameter_registry,
)
from .state import EngineStateArtifact

_STORAGE_OPERATIONS = tensor_storage_operations()


def _parameter_plan(configuration: ConfigurationRecord) -> ParameterShapePlan:
    try:
        admitted, _configuration_identity = reauthenticate_configuration(configuration)
        return plan_parameter_shapes(admitted.model_configuration)
    except ConfigurationAuthenticationError as error:
        raise EngineStateDumpError(
            EngineStateDumpErrorCode.INVALID_CONFIGURATION,
            "engine.dump_state could not reauthenticate the configuration",
        ) from error
    except MemoryError as error:
        raise EngineStateDumpError(
            EngineStateDumpErrorCode.ALLOCATION_FAILED,
            "engine-state parameter plan allocation failed",
        ) from error
    except (AttributeError, TypeError, ValueError) as error:
        raise EngineStateDumpError(
            EngineStateDumpErrorCode.EXTENT_UNREPRESENTABLE,
            "engine-state parameter plan is not representable",
        ) from error


def _registry_views(
    registry: ParameterRegistry,
    plan: ParameterShapePlan,
) -> tuple[TensorView, ...]:
    try:
        return reauthenticate_parameter_registry(registry, plan)
    except ParameterGenerationAuthenticationError as error:
        raise EngineStateDumpError(
            EngineStateDumpErrorCode.PARAMETER_GENERATION_MISMATCH,
            "engine-state registry differs from its published parameter generation",
        ) from error
    except (ParameterRegistryAuthenticationError, TensorViewError, TypeError, ValueError) as error:
        raise EngineStateDumpError(
            EngineStateDumpErrorCode.INVALID_PARAMETER_REGISTRY,
            "engine.dump_state registry differs from the configuration-owned plan",
        ) from error


def _stable_host_value(
    descriptor: ParameterShapeDescriptor,
    view: TensorView,
) -> tuple[NDArray[np.float32], bytes]:
    stable, payload = ParameterHostCapture(
        _STORAGE_OPERATIONS.copy_to_host,
        partial(EngineStateDumpError, EngineStateDumpErrorCode.INVALID_PARAMETER_REGISTRY),
        partial(EngineStateDumpError, EngineStateDumpErrorCode.NONFINITE_VALUE),
        partial(EngineStateDumpError, EngineStateDumpErrorCode.ALLOCATION_FAILED),
        EngineStateDumpError,
        (AttributeError, RuntimeError, TypeError, ValueError, TensorViewError),
    ).capture(
        view,
        descriptor.shape.dimensions,
        descriptor.shape.checked_element_count * 4,
        descriptor.name.canonical_name,
    )
    return stable, payload


def _snapshot(
    plan: ParameterShapePlan,
    registry: ParameterRegistry,
) -> tuple[tuple[tuple[ParameterShapeDescriptor, bytes], ...], str]:
    views = _registry_views(registry, plan)
    payloads: list[tuple[ParameterShapeDescriptor, bytes]] = []
    for descriptor, view in zip(plan, views, strict=True):
        _value, payload = _stable_host_value(descriptor, view)
        payloads.append((descriptor, payload))
    _registry_views(registry, plan)
    try:
        generation_id = parameter_fingerprint(
            tuple(HostParameter(descriptor, payload) for descriptor, payload in payloads)
        )
    except MemoryError as error:
        raise EngineStateDumpError(
            EngineStateDumpErrorCode.ALLOCATION_FAILED,
            "engine-state parameter identity allocation failed",
        ) from error
    except (CanonicalReferenceError, TypeError, ValueError) as error:
        raise EngineStateDumpError(
            EngineStateDumpErrorCode.INVALID_PARAMETER_REGISTRY,
            "engine-state parameter identity could not be authenticated",
        ) from error
    return tuple(payloads), generation_id


def _record_sources(
    captured: tuple[tuple[ParameterShapeDescriptor, bytes], ...],
) -> tuple[TensorRecordSource, ...]:
    return captured_parameter_record_sources(
        captured,
        partial(EngineStateDumpError, EngineStateDumpErrorCode.ALLOCATION_FAILED),
        partial(EngineStateDumpError, EngineStateDumpErrorCode.INVALID_PARAMETER_REGISTRY),
    )


class _ArtifactPublishingSink(ParameterArtifactPublishingSink[EngineStateArtifact]):
    def __init__(
        self, destination: TensorPackStagedSink, generation_id: str, fingerprint: str
    ) -> None:
        def create_artifact(receipt: TensorPackWriteReceipt) -> EngineStateArtifact:
            return EngineStateArtifact(
                byte_count=receipt.file_byte_count,
                sha256=receipt.sha256,
                parameter_generation_id=generation_id,
                parameter_fingerprint=fingerprint,
            )

        super().__init__(destination, create_artifact)


def dump_state(
    configuration: ConfigurationRecord,
    parameters: ParameterRegistry,
    destination: TensorPackStagedSink,
    *,
    resource_budget: TensorPackResourceBudget,
) -> EngineStateArtifact:
    """Snapshot and create-once publish one canonical parameter TensorPack.

    The explicit device-to-host checkpoint capture is state serialization, not hidden
    materialization inside a logical numerical operator.
    """

    plan = _parameter_plan(configuration)
    captured, fingerprint = _snapshot(plan, parameters)
    sources = _record_sources(captured)
    publishing_sink = _ArtifactPublishingSink(
        destination, parameters.parameter_generation_id, fingerprint
    )
    try:
        write_tensor_pack(publishing_sink, sources, resource_budget=resource_budget)
        return publishing_sink.artifact
    except EngineStateDumpError:
        raise
    except MemoryError as error:
        raise EngineStateDumpError(
            EngineStateDumpErrorCode.ALLOCATION_FAILED,
            "engine-state TensorPack publication allocation failed",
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
        raise EngineStateDumpError(
            EngineStateDumpErrorCode.TENSORPACK_PUBLICATION_FAILED,
            "engine.dump_state could not publish the complete TensorPack artifact",
        ) from error
