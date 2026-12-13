"""Atomic PRNG-001 materialization of a fresh Triton GPU parameter registry."""

from __future__ import annotations

import sys
from functools import partial
from typing import Never

from kamerton_canonical.configuration import (
    AuthenticatedInitializationInput,
)
from kamerton_python_shared.initialization.values import (
    HostMaterializationError,
    HostNonFiniteError,
    HostPlanError,
    require_initialization_seed,
)
from kamerton_python_shared.initialization.values import (
    HostParameter as _HostParameter,
)
from kamerton_python_shared.initialization.values import (
    materialize_host_parameters as shared_materialize_host_parameters,
)
from kamerton_python_shared.initialization.values import (
    parameter_fingerprint as shared_parameter_fingerprint,
)

from kamerton_triton.configuration import (
    AdmittedConfiguration,
    ModelConfiguration,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_triton.data_type import TensorView, TensorViewError

from .._configuration import ConfigurationAuthenticationError, reauthenticate_configuration
from .._materialization_capacity import require_parameter_capacity
from .._owned_tensor import EngineDevice
from ..errors import ParameterInitializationError, ParameterInitializationErrorCode
from .parameter_registry import ParameterRegistry

_FP32_BYTE_COUNT = 4


def _refuse(code: ParameterInitializationErrorCode, message: str) -> Never:
    raise ParameterInitializationError(code, message)


def _reauthenticate_configuration(
    configuration: AdmittedConfiguration,
) -> AdmittedConfiguration:
    try:
        return reauthenticate_configuration(configuration)
    except ConfigurationAuthenticationError as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.INVALID_CONFIGURATION,
            "engine.initialize could not reauthenticate the configuration",
        ) from error


def _reauthenticate_device_anchor(device: EngineDevice) -> None:
    if type(device) is not EngineDevice or type(device.anchor) is not TensorView:
        _refuse(
            ParameterInitializationErrorCode.DEVICE_ANCHOR_AUTHENTICATION_FAILED,
            "engine.initialize requires an exact admitted TensorView device anchor",
        )
    device_anchor, operations = device.anchor, device.operations
    try:
        operations.reauthenticate_view(device_anchor)
    except (AttributeError, TypeError, TensorViewError) as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.DEVICE_ANCHOR_AUTHENTICATION_FAILED,
            "engine.initialize device anchor no longer matches its admitted storage",
        ) from error
    if not operations.has_executable_gpu_device(device_anchor):
        _refuse(
            ParameterInitializationErrorCode.GPU_DEVICE_UNAVAILABLE,
            "engine.initialize requires an executable GPU device anchor",
        )


def _require_representable_plan(model: ModelConfiguration) -> ParameterShapePlan:
    plan = plan_parameter_shapes(model)
    scalar_count = (
        model.model_width * model.input_width
        + 3 * model.block_count * model.model_width * model.intermediate_width
        + model.output_width * model.model_width
        + model.model_width * (model.block_count + 1)
        + (model.output_width if model.output_bias else 0)
    )
    if scalar_count > sys.maxsize // _FP32_BYTE_COUNT or len(plan) > sys.maxsize:
        _refuse(
            ParameterInitializationErrorCode.EXTENT_UNREPRESENTABLE,
            "complete fp32 parameter storage is not representable on this target",
        )
    return plan


def _materialize_host_parameters(
    model: ModelConfiguration, plan: ParameterShapePlan, parameter_seed: int
) -> tuple[_HostParameter, ...]:
    """Delegate the one numeric family mechanism; retain python_triton's typed refusal policy."""
    try:
        return shared_materialize_host_parameters(model, plan, parameter_seed, typed_failures=True)
    except HostPlanError as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.PLAN_MISMATCH, str(error)
        ) from error
    except HostNonFiniteError as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.NONFINITE_VALUE, str(error)
        ) from error
    except HostMaterializationError as error:
        if isinstance(error.cause, MemoryError):
            raise ParameterInitializationError(
                ParameterInitializationErrorCode.ALLOCATION_FAILED,
                "host parameter candidate allocation failed",
            ) from error
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.RANDOM_GENERATION_FAILED,
            f"{error.parameter_name} random generation failed: {error.cause}",
        ) from error
    except MemoryError as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.ALLOCATION_FAILED,
            "complete host parameter candidate allocation failed",
        ) from error
    except (RuntimeError, ValueError) as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.RANDOM_GENERATION_FAILED,
            f"strict normal sampler admission failed: {error}",
        ) from error


def _parameter_fingerprint(parameters: tuple[_HostParameter, ...]) -> str:
    """Retain python_triton allocation policy around the same ordered family fingerprint bytes."""
    try:
        return shared_parameter_fingerprint(parameters)
    except MemoryError as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.ALLOCATION_FAILED,
            "parameter fingerprint allocation failed",
        ) from error


def _materialize_gpu_views(
    parameters: tuple[_HostParameter, ...],
    device: EngineDevice,
) -> tuple[TensorView, ...]:
    device_anchor, operations = device.anchor, device.operations
    views: list[TensorView] = []
    try:
        for parameter in parameters:
            try:
                tensor = operations.bind_fp32_payload_bytes(
                    device_anchor,
                    parameter.descriptor.shape.dimensions,
                    parameter.payload_bytes,
                )
            except (AttributeError, TensorViewError) as error:
                raise ParameterInitializationError(
                    ParameterInitializationErrorCode.DEVICE_ANCHOR_AUTHENTICATION_FAILED,
                    "device anchor changed during GPU parameter allocation",
                ) from error
            views.append(operations.admit_contiguous_tensor(tensor))
    except ParameterInitializationError:
        raise
    except (MemoryError, RuntimeError) as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.ALLOCATION_FAILED,
            f"fresh GPU parameter allocation failed: {error}",
        ) from error
    except (TypeError, ValueError) as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.PLAN_MISMATCH,
            f"fresh GPU parameter admission failed: {error}",
        ) from error
    return tuple(views)


def initialize(
    configuration: AdmittedConfiguration,
    device: EngineDevice,
    *,
    initialization_input: AuthenticatedInitializationInput,
) -> ParameterRegistry:
    """Atomically initialize one complete fresh GPU parameter generation."""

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
    _reauthenticate_device_anchor(device)
    plan = _require_representable_plan(admitted.model_configuration)
    require_parameter_capacity(admitted.model_configuration, device)
    host_parameters = _materialize_host_parameters(
        admitted.model_configuration, plan, parameter_seed
    )
    generation_id = _parameter_fingerprint(host_parameters)
    tensor_views = _materialize_gpu_views(host_parameters, device)
    try:
        return ParameterRegistry._create(plan, tensor_views, generation_id, device)
    except (AttributeError, TypeError, TensorViewError) as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.DEVICE_ANCHOR_AUTHENTICATION_FAILED,
            "device anchor changed before parameter registry publication",
        ) from error
