"""Atomic shared-PRNG materialization of a fresh JAX parameter registry on the route's device."""

from __future__ import annotations

import sys
from functools import partial
from typing import Never

import numpy as np
from kamerton_canonical.configuration import (
    AuthenticatedInitializationInput,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_python_shared.data_type.storage import parameter_plan_extent
from kamerton_python_shared.initialization.values import (
    HostParameter,
    materialize_host_parameters,
    parameter_fingerprint,
    require_initialization_seed,
)
from kamerton_python_shared.random_number_generation import (
    NormalSamplerWindowExhaustedError,
    RandomInputError,
)

from kamerton_jax.configuration import (
    ConfigurationError,
    ConfigurationRecord,
    ModelConfiguration,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_jax.data_type import TensorView, TensorViewError
from kamerton_jax.kernels.storage_port import tensor_storage_operations

from .._configuration import ConfigurationAuthenticationError, reauthenticate_configuration
from .._materialization_capacity import require_device_capacity, require_host_capacity
from ..errors import ParameterInitializationError, ParameterInitializationErrorCode
from .parameter_registry import ParameterRegistry

_STORAGE_OPERATIONS = tensor_storage_operations()

_SHARED_INITIALIZE_PARAMETERS = materialize_host_parameters
_SHARED_PARAMETER_FINGERPRINT = parameter_fingerprint


def _refuse(code: ParameterInitializationErrorCode, message: str) -> Never:
    raise ParameterInitializationError(code, message)


def _reauthenticate_configuration(configuration: ConfigurationRecord) -> ConfigurationRecord:
    try:
        admitted, _configuration_sha256 = reauthenticate_configuration(configuration)
        return admitted
    except ConfigurationAuthenticationError as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.INVALID_CONFIGURATION,
            "engine.initialize could not reauthenticate the configuration",
        ) from error


def _reauthenticate_device_anchor(device_anchor: TensorView) -> None:
    if type(device_anchor) is not TensorView:
        _refuse(
            ParameterInitializationErrorCode.DEVICE_ANCHOR_AUTHENTICATION_FAILED,
            "engine.initialize requires an exact admitted TensorView device anchor",
        )
    try:
        _STORAGE_OPERATIONS.reauthenticate_view(device_anchor)
    except (AttributeError, TypeError, TensorViewError) as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.DEVICE_ANCHOR_AUTHENTICATION_FAILED,
            "engine.initialize device anchor no longer matches its admitted storage",
        ) from error
    if not _STORAGE_OPERATIONS.is_route_device(device_anchor):
        device = _STORAGE_OPERATIONS.selected_execution_device()
        _refuse(
            ParameterInitializationErrorCode(device.unavailable_code),
            f"engine.initialize requires an executable {device.storage_name} device anchor",
        )


def _require_representable_plan(model: ModelConfiguration) -> ParameterShapePlan:
    try:
        count, payload_bytes = parameter_plan_extent(model)
    except (AttributeError, ConfigurationError) as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.INVALID_CONFIGURATION,
            "engine.initialize could not derive the configuration-owned parameter plan",
        ) from error
    if payload_bytes > sys.maxsize or count > sys.maxsize:
        _refuse(
            ParameterInitializationErrorCode.EXTENT_UNREPRESENTABLE,
            "complete fp32 parameter storage is not representable on this target",
        )
    try:
        require_host_capacity(payload_bytes, "parameter masters")
    except MemoryError as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.ALLOCATION_FAILED, str(error)
        ) from error
    return plan_parameter_shapes(model)


def _materialize_host_parameters(
    model: ModelConfiguration, plan: ParameterShapePlan, parameter_seed: int
) -> tuple[tuple[HostParameter, ...], str]:
    try:
        require_host_capacity(
            sum(item.shape.checked_element_count * 4 for item in plan), "initial parameter payloads"
        )
        parameters = _SHARED_INITIALIZE_PARAMETERS(model, plan, parameter_seed)
    except MemoryError as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.ALLOCATION_FAILED,
            "complete host parameter candidate allocation failed",
        ) from error
    except (NormalSamplerWindowExhaustedError, RandomInputError, RuntimeError) as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.RANDOM_GENERATION_FAILED,
            f"shared Python-family parameter generation failed: {error}",
        ) from error
    except (CanonicalReferenceError, TypeError, ValueError) as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.PLAN_MISMATCH,
            f"shared Python-family parameter candidate was invalid: {error}",
        ) from error
    try:
        return parameters, _SHARED_PARAMETER_FINGERPRINT(parameters)
    except MemoryError as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.ALLOCATION_FAILED,
            "shared parameter fingerprint allocation failed",
        ) from error
    except (CanonicalReferenceError, TypeError, ValueError) as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.PLAN_MISMATCH,
            f"shared parameter fingerprint input was invalid: {error}",
        ) from error


def _device_plan() -> str:
    """The selected route's device word in refusals: "GPU" on the GPU route, "CPU" on CPU."""
    return _STORAGE_OPERATIONS.selected_execution_device().plan_name


def _materialize_device_views(
    parameters: tuple[HostParameter, ...],
    plan: ParameterShapePlan,
    device_anchor: TensorView,
) -> tuple[TensorView, ...]:
    expected_names = tuple(descriptor.name.canonical_name for descriptor in plan)
    if tuple(item.descriptor.name.canonical_name for item in parameters) != expected_names:
        _refuse(
            ParameterInitializationErrorCode.PLAN_MISMATCH,
            "shared parameter names or order differ from the configuration-owned plan",
        )
    try:
        require_device_capacity(
            device_anchor,
            sum(len(parameter.payload_bytes) for parameter in parameters),
            "fresh parameter masters",
        )
        views = [
            _STORAGE_OPERATIONS.admit_host_array_on_device(
                np.frombuffer(parameter.payload_bytes, dtype="<f4").reshape(
                    descriptor.shape.dimensions
                ),
                device_anchor,
            )
            for parameter, descriptor in zip(parameters, plan, strict=True)
        ]
    except MemoryError as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.ALLOCATION_FAILED,
            f"fresh JAX {_device_plan()} parameter allocation failed",
        ) from error
    except (RuntimeError, TensorViewError) as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.ALLOCATION_FAILED,
            f"fresh JAX {_device_plan()} parameter allocation failed: {error}",
        ) from error
    except (AttributeError, TypeError, ValueError) as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.PLAN_MISMATCH,
            f"fresh JAX {_device_plan()} parameter admission failed: {error}",
        ) from error
    return tuple(views)


def initialize(
    configuration: ConfigurationRecord,
    device_anchor: TensorView,
    *,
    initialization_input: AuthenticatedInitializationInput,
) -> ParameterRegistry:
    """Atomically initialize one complete fresh JAX-device parameter generation."""

    admitted = _reauthenticate_configuration(configuration)
    parameter_seed = require_initialization_seed(
        admitted.workload_configuration,
        initialization_input,
        partial(
            ParameterInitializationError, ParameterInitializationErrorCode.INVALID_CONFIGURATION
        ),
        partial(
            ParameterInitializationError,
            ParameterInitializationErrorCode.INVALID_INITIALIZATION_INPUT,
        ),
    )
    _reauthenticate_device_anchor(device_anchor)
    plan = _require_representable_plan(admitted.model_configuration)
    host_parameters, generation_id = _materialize_host_parameters(
        admitted.model_configuration, plan, parameter_seed
    )
    tensor_views = _materialize_device_views(host_parameters, plan, device_anchor)
    try:
        return ParameterRegistry._create(plan, tensor_views, generation_id, device_anchor)
    except ParameterInitializationError:
        raise
    except (AttributeError, RuntimeError, TypeError, ValueError, TensorViewError) as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.PLAN_MISMATCH,
            "fresh JAX parameter registry could not be authenticated",
        ) from error
