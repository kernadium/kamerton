"""Atomic GRAPH-001 forward composition over one compiled JAX graph."""

from __future__ import annotations

from functools import partial
from typing import ClassVar, Never, final

from kamerton_python_shared.graph.records import ForwardResultFields
from kamerton_python_shared.parameters.registry_storage import ParameterRegistryAdmission

from kamerton_jax import kernels
from kamerton_jax.configuration import (
    ConfigurationRecord,
    ModelConfiguration,
    ParameterShapePlan,
    WorkloadConfiguration,
    plan_parameter_shapes,
)
from kamerton_jax.data_type import (
    ElementDataType,
    TensorView,
    TensorViewClass,
    TensorViewError,
)
from kamerton_jax.kernels.storage_port import tensor_storage_operations

from ._composed_graph_execution import execute_composed_forward
from ._configuration import (
    AdmittedGraphConfiguration,
    GraphConfigurationRefusals,
    admit_graph_configuration,
)
from ._graph_numeric_route import GraphNumericRoute
from .cache.activation_cache import (
    ActivationCache,
    ActivationCacheAuthenticationError,
    ActivationCacheCandidate,
    BlockActivationCacheEntry,
    FinalNormalizationCacheEntry,
    create_activation_cache,
    require_batch_identity,
)
from .errors import GraphForwardError, GraphForwardErrorCode
from .parameters.parameter_registry import (
    ParameterRegistry,
    ParameterRegistryAuthenticationError,
    reauthenticate_parameter_registry,
)
from .program_owner import ProgramOwner

_STORAGE_OPERATIONS = tensor_storage_operations()


@final
class ForwardResult(ForwardResultFields[TensorView, ActivationCache]):
    """One fresh graph output and its exact matching backward authority."""

    __slots__ = ("_activation_cache", "_output")
    _immutability_message: ClassVar[str] = "ForwardResult is immutable"

    _view_type = TensorView
    _cache_type = ActivationCache
    _construction_message = "ForwardResult values are created only by engine.forward"
    _boundary_message = "forward result requires exact engine-owned values"
    _cache_output_message = "forward result output differs from its activation cache"


def _refuse(code: GraphForwardErrorCode, message: str) -> Never:
    raise GraphForwardError(code, message)


_CONFIGURATION_REFUSALS = GraphConfigurationRefusals(
    error_type=GraphForwardError,
    invalid_configuration_code=GraphForwardErrorCode.INVALID_CONFIGURATION,
    unsupported_route_code=GraphForwardErrorCode.UNSUPPORTED_EXECUTION_ROUTE,
)


def _admit_configuration(configuration: ConfigurationRecord) -> AdmittedGraphConfiguration:
    return admit_graph_configuration(
        configuration,
        operation="engine.forward",
        loss_required=False,
        refusals=_CONFIGURATION_REFUSALS,
    )


_parameter_registry_admission = ParameterRegistryAdmission[
    ParameterRegistry, ParameterShapePlan, TensorView
](
    reauthenticate_parameter_registry,
    ParameterRegistryAuthenticationError,
    partial(GraphForwardError, GraphForwardErrorCode.INVALID_PARAMETER_REGISTRY),
    "engine.forward parameter registry no longer matches the configuration",
)


def _require_registry(
    configuration: ConfigurationRecord, registry: ParameterRegistry
) -> tuple[TensorView, ...]:
    return _parameter_registry_admission.require(
        registry, lambda: plan_parameter_shapes(configuration.model_configuration)
    )


def _require_unchanged_registry(
    configuration: ConfigurationRecord,
    registry: ParameterRegistry,
    expected_views: tuple[TensorView, ...],
    expected_generation: str,
) -> None:
    observed = _require_registry(configuration, registry)
    if (
        registry.parameter_generation_id != expected_generation
        or len(observed) != len(expected_views)
        or any(
            observed_view is not expected_view
            for observed_view, expected_view in zip(observed, expected_views, strict=True)
        )
    ):
        _refuse(
            GraphForwardErrorCode.INVALID_PARAMETER_REGISTRY,
            "parameter registry structure changed during engine.forward",
        )


def _require_input(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    input_tensor: TensorView,
    parameter_device: TensorView,
) -> None:
    if type(input_tensor) is not TensorView:
        _refuse(GraphForwardErrorCode.INVALID_INPUT, "graph input must be an exact TensorView")
    try:
        _STORAGE_OPERATIONS.reauthenticate_view(input_tensor)
    except (AttributeError, TypeError, TensorViewError) as error:
        raise GraphForwardError(
            GraphForwardErrorCode.INVALID_INPUT,
            "graph input no longer matches its admitted storage",
        ) from error
    descriptor = input_tensor.descriptor
    if (
        descriptor.shape_dimensions != (workload.batch_size, model.input_width)
        or descriptor.element_dtype is not ElementDataType.FP32
        or descriptor.view_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
    ):
        _refuse(
            GraphForwardErrorCode.INVALID_INPUT,
            "graph input shape, dtype, or layout differs from its configuration",
        )
    device = _STORAGE_OPERATIONS.selected_execution_device()
    if not _STORAGE_OPERATIONS.is_route_device(input_tensor):
        _refuse(
            GraphForwardErrorCode(device.unavailable_code),
            f"engine.forward requires an executable {device.storage_name} graph input",
        )
    if not _STORAGE_OPERATIONS.same_device(parameter_device, input_tensor):
        _refuse(
            GraphForwardErrorCode.DEVICE_MISMATCH,
            f"graph input and parameter registry must inhabit one {device.storage_name} device",
        )


def _execute_graph(
    model: ModelConfiguration,
    parameter_views: tuple[TensorView, ...],
    route: GraphNumericRoute,
    compute_input: TensorView,
    *,
    programs: ProgramOwner | None = None,
) -> tuple[
    TensorView,
    tuple[BlockActivationCacheEntry, ...],
    FinalNormalizationCacheEntry,
]:
    try:
        composed = execute_composed_forward(
            model,
            parameter_views,
            compute_input,
            route.compute_dtype,
            programs=programs,
        )
    except kernels.KernelError:
        raise
    except (AttributeError, RuntimeError, TensorViewError, TypeError, ValueError) as error:
        raise GraphForwardError(
            GraphForwardErrorCode.CACHE_PUBLICATION_FAILED,
            "engine.forward refused its incomplete cache candidate",
        ) from error
    return composed.output, composed.blocks, composed.final_normalization


def forward(
    configuration: ConfigurationRecord,
    parameters: ParameterRegistry,
    input_tensor: TensorView,
    *,
    batch_identity: str,
    programs: ProgramOwner | None = None,
) -> ForwardResult:
    """Execute and atomically publish one admitted GRAPH-001 forward result."""

    admitted_configuration = _admit_configuration(configuration)
    admitted = admitted_configuration.configuration
    configuration_sha256 = admitted_configuration.configuration_sha256
    try:
        checked_batch_identity = require_batch_identity(batch_identity)
    except ValueError as error:
        raise GraphForwardError(
            GraphForwardErrorCode.INVALID_BATCH_IDENTITY,
            "engine.forward requires a bounded canonical batch identity",
        ) from error
    parameter_views = _require_registry(admitted, parameters)
    parameter_generation_id = parameters.parameter_generation_id
    model = admitted.model_configuration
    workload = admitted_configuration.workload
    _require_input(model, workload, input_tensor, parameter_views[0])
    route = GraphNumericRoute(admitted_configuration.compute_dtype)
    compute_input = route.initial_activation(input_tensor)
    output, blocks, final_cache = _execute_graph(
        model,
        parameter_views,
        route,
        compute_input,
        programs=programs,
    )
    _require_unchanged_registry(
        admitted,
        parameters,
        parameter_views,
        parameter_generation_id,
    )
    try:
        _STORAGE_OPERATIONS.reauthenticate_view(input_tensor)
        activation_cache = create_activation_cache(
            ActivationCacheCandidate(
                configuration_sha256,
                model,
                workload,
                parameter_generation_id,
                checked_batch_identity,
                compute_input,
                output,
                blocks,
                final_cache,
            ),
            parameters,
            parameter_views,
        )
        return ForwardResult._create(output, activation_cache)
    except (ActivationCacheAuthenticationError, TensorViewError, TypeError, ValueError) as error:
        raise GraphForwardError(
            GraphForwardErrorCode.CACHE_PUBLICATION_FAILED,
            "engine.forward could not authenticate its complete activation cache",
        ) from error
