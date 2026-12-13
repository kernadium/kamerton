"""Atomic FP32/BF16 GRAPH-001 composition over project Triton kernels."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import ClassVar, Never, final

from kamerton_python_shared.graph.records import ForwardResultFields
from kamerton_python_shared.parameters.registry_storage import ParameterRegistryAdmission

from kamerton_triton import kernels
from kamerton_triton.configuration import (
    AdmittedConfiguration,
    ConfigurationError,
    ModelConfiguration,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_triton.data_type import ElementDataType, TensorView, TensorViewError
from kamerton_triton.kernels import KernelExecutionScope
from kamerton_triton.kernels._nonfinite import (
    NonfinitePhase,
    begin_nonfinite_phase,
    complete_nonfinite_phase,
)

from ._configuration import ConfigurationAuthenticationError, reauthenticate_configuration
from ._execution_route import (
    UnsupportedExecutionRouteError,
    compute_element_dtype,
    require_execution_route,
)
from ._owned_tensor import EngineDevice, EngineDeviceOperations
from .cache.activation_cache import (
    ActivationCache,
    ActivationCacheAuthenticationError,
    ActivationCacheCandidate,
    BlockActivationCacheEntry,
    FinalNormalizationCacheEntry,
    create_activation_cache,
)
from .errors import GraphForwardError, GraphForwardErrorCode
from .parameters._compute_parameters import ComputeParameterRegistry, create_compute_parameters
from .parameters.parameter_registry import (
    ParameterRegistry,
    ParameterRegistryAuthenticationError,
    reauthenticate_parameter_registry,
)


@dataclass(frozen=True, slots=True)
class _ForwardExecution:
    configuration_sha256: str
    configuration: AdmittedConfiguration
    registry: ComputeParameterRegistry
    scope: KernelExecutionScope
    finite_phase: NonfinitePhase
    device_operations: EngineDeviceOperations

    @property
    def model(self) -> ModelConfiguration:
        return self.configuration.model_configuration


@final
class ForwardResult(ForwardResultFields[TensorView, ActivationCache]):
    """One fresh graph prediction and its exact matching backward authority."""

    __slots__ = ("_activation_cache", "_output")
    _immutability_message: ClassVar[str] = "ForwardResult is immutable"

    _view_type = TensorView
    _cache_type = ActivationCache
    _construction_message = "ForwardResult values are created only by engine.forward"
    _boundary_message = "forward result requires exact engine-owned values"
    _cache_output_message = "forward result output differs from its activation cache"


def _refuse(code: GraphForwardErrorCode, message: str) -> Never:
    raise GraphForwardError(code, message)


def _require_batch_identity(batch_identity: str) -> str:
    try:
        KernelExecutionScope(batch_identity, "0" * 64)
    except (TypeError, ValueError) as error:
        raise GraphForwardError(
            GraphForwardErrorCode.INVALID_BATCH_IDENTITY,
            "engine.forward requires a bounded canonical batch identity",
        ) from error
    return batch_identity


_parameter_registry_admission = ParameterRegistryAdmission[
    ParameterRegistry, ParameterShapePlan, TensorView
](
    reauthenticate_parameter_registry,
    ParameterRegistryAuthenticationError,
    partial(GraphForwardError, GraphForwardErrorCode.INVALID_PARAMETER_REGISTRY),
    "engine.forward parameter registry no longer matches the admitted configuration",
)


def _require_registry(
    configuration: AdmittedConfiguration, registry: ParameterRegistry
) -> tuple[TensorView, ...]:
    return _parameter_registry_admission.require(
        registry, lambda: plan_parameter_shapes(configuration.model_configuration)
    )


def _require_input(
    configuration: AdmittedConfiguration,
    input_tensor: TensorView,
    parameter_device: EngineDevice,
) -> None:
    if type(input_tensor) is not TensorView:
        _refuse(GraphForwardErrorCode.INVALID_INPUT, "graph input must be an exact TensorView")
    operations = parameter_device.operations
    try:
        operations.reauthenticate_view(input_tensor)
    except (AttributeError, TypeError, TensorViewError) as error:
        raise GraphForwardError(
            GraphForwardErrorCode.INVALID_INPUT,
            "graph input no longer matches its admitted storage",
        ) from error
    descriptor = input_tensor.descriptor
    if (
        descriptor.shape_dimensions
        != (
            configuration.require_workload().batch_size,
            configuration.model_configuration.input_width,
        )
        or descriptor.element_dtype
        not in (ElementDataType.FP32, compute_element_dtype(configuration))
        or operations.requires_grad(input_tensor)
    ):
        _refuse(
            GraphForwardErrorCode.INVALID_INPUT,
            "graph input shape, dtype, or autograd state differs from its configuration",
        )
    if not operations.has_executable_gpu_device(input_tensor):
        _refuse(
            GraphForwardErrorCode.GPU_DEVICE_UNAVAILABLE,
            "engine.forward requires an executable GPU graph input",
        )
    if not operations.same_device(parameter_device.anchor, input_tensor):
        _refuse(
            GraphForwardErrorCode.DEVICE_MISMATCH,
            "graph input and parameter registry must inhabit one GPU device",
        )


def _project(
    input_tensor: TensorView,
    weight: TensorView,
    finite_phase: NonfinitePhase,
    operations: EngineDeviceOperations,
) -> TensorView:
    try:
        transposed_weight = operations.transpose_rank_two(weight)
    except (AttributeError, RuntimeError, TypeError, TensorViewError) as error:
        raise GraphForwardError(
            GraphForwardErrorCode.INVALID_PARAMETER_REGISTRY,
            "projection weight changed after registry authentication",
        ) from error
    return kernels.matrix_multiplication(
        input_tensor,
        transposed_weight,
        _finite_phase=finite_phase,
    ).result


def _forward_block(
    execution: _ForwardExecution,
    residual_stream: TensorView,
    block_number: int,
) -> tuple[TensorView, BlockActivationCacheEntry]:
    model = execution.model
    registry = execution.registry
    finite_phase = execution.finite_phase
    prefix = f"blocks.{block_number:08d}."
    normalization = kernels.rms_norm_forward(
        residual_stream,
        registry[prefix + "normalization_scale"].tensor_view,
        model.rms_epsilon,
        execution.scope,
        _finite_phase=finite_phase,
    )
    normalized = normalization.normalized
    up_projection = _project(
        normalized,
        registry[prefix + "up_projection.weight"].tensor_view,
        finite_phase,
        execution.device_operations,
    )
    gate_projection = _project(
        normalized,
        registry[prefix + "gate_projection.weight"].tensor_view,
        finite_phase,
        execution.device_operations,
    )
    swiglu = kernels.swiglu_forward(
        up_projection,
        gate_projection,
        execution.scope,
        _finite_phase=finite_phase,
    )
    block_delta = _project(
        swiglu.gated_activation,
        registry[prefix + "down_projection.weight"].tensor_view,
        finite_phase,
        execution.device_operations,
    )
    next_residual = kernels.residual_forward(
        residual_stream,
        block_delta,
        _finite_phase=finite_phase,
    ).next_residual_stream
    cache = BlockActivationCacheEntry(
        block_number,
        normalization.cache,
        normalized,
        up_projection,
        swiglu.cache,
        swiglu.gated_activation,
        next_residual,
    )
    return next_residual, cache


def _output_forward(
    execution: _ForwardExecution,
    final_normalized: TensorView,
) -> TensorView:
    model = execution.model
    registry = execution.registry
    finite_phase = execution.finite_phase
    weight = registry["output_projection.weight"].tensor_view
    if model.output_bias:
        return kernels.dense_forward(
            final_normalized,
            weight,
            registry["output_projection.bias"].tensor_view,
            _finite_phase=finite_phase,
        ).result
    return _project(final_normalized, weight, finite_phase, execution.device_operations)


def _execute_forward(
    execution: _ForwardExecution,
    input_tensor: TensorView,
) -> ActivationCacheCandidate:
    """Build one complete private graph-cache candidate without publishing it."""

    finite_phase = execution.finite_phase
    compute_input = kernels.dtype_conversion(
        input_tensor,
        compute_element_dtype(execution.configuration),
        _finite_phase=finite_phase,
    ).result
    residual_stream = _project(
        compute_input,
        execution.registry["input_projection.weight"].tensor_view,
        finite_phase,
        execution.device_operations,
    )
    blocks: list[BlockActivationCacheEntry] = []
    for block_number in range(execution.model.block_count):
        residual_stream, block = _forward_block(execution, residual_stream, block_number)
        blocks.append(block)
    final_normalization = kernels.rms_norm_forward(
        residual_stream,
        execution.registry["final_normalization.normalization_scale"].tensor_view,
        execution.model.rms_epsilon,
        execution.scope,
        _finite_phase=finite_phase,
    )
    output = _output_forward(execution, final_normalization.normalized)
    return ActivationCacheCandidate(
        execution.configuration_sha256,
        execution.configuration,
        execution.scope,
        compute_input,
        output,
        tuple(blocks),
        FinalNormalizationCacheEntry(
            final_normalization.cache,
            final_normalization.normalized,
        ),
        execution.registry,
    )


def _admit_forward_configuration(configuration: AdmittedConfiguration) -> AdmittedConfiguration:
    """Authenticate the common cached and no-retain graph route."""

    try:
        admitted = reauthenticate_configuration(configuration)
        admitted.require_workload()
    except (ConfigurationAuthenticationError, ConfigurationError) as error:
        raise GraphForwardError(
            GraphForwardErrorCode.INVALID_CONFIGURATION,
            "engine.forward could not reauthenticate the configuration",
        ) from error
    try:
        require_execution_route(admitted)
    except UnsupportedExecutionRouteError as error:
        raise GraphForwardError(
            GraphForwardErrorCode.UNSUPPORTED_EXECUTION_ROUTE,
            "engine.forward requires an implemented compute-storage route",
        ) from error
    return admitted


def forward(
    configuration: AdmittedConfiguration,
    parameters: ParameterRegistry,
    input_tensor: TensorView,
    *,
    batch_identity: str,
) -> ForwardResult:
    """Execute and atomically publish one FP32/BF16 graph forward result."""

    admitted = _admit_forward_configuration(configuration)
    checked_batch_identity = _require_batch_identity(batch_identity)
    parameter_views = _require_registry(admitted, parameters)
    operations = parameters.device_operations
    scope = KernelExecutionScope(
        checked_batch_identity,
        parameters.parameter_generation_id,
    )
    _require_input(admitted, input_tensor, EngineDevice(parameter_views[0], operations))
    finite_phase = begin_nonfinite_phase(input_tensor)
    compute_parameters = create_compute_parameters(
        parameters, compute_element_dtype(admitted), finite_phase
    )
    candidate = _execute_forward(
        _ForwardExecution(
            admitted.configuration_sha256,
            admitted,
            compute_parameters,
            scope,
            finite_phase,
            operations,
        ),
        input_tensor,
    )
    complete_nonfinite_phase(finite_phase, "engine.forward")
    try:
        cache = create_activation_cache(candidate, parameters, parameter_views)
        return ForwardResult._create(candidate.output, cache)
    except (ActivationCacheAuthenticationError, TypeError, ValueError) as error:
        raise GraphForwardError(
            GraphForwardErrorCode.CACHE_PUBLICATION_FAILED,
            "engine.forward could not authenticate its complete activation cache",
        ) from error
