"""Atomic FP32/BF16 graph backward composition and publication."""

from __future__ import annotations

from functools import partial
from typing import ClassVar, Never, final

from kamerton_python_shared.data_type.storage import (
    require_unchanged_parameter_generation,
)
from kamerton_python_shared.graph.records import (
    BackwardResultFields,
    GraphBackwardComputation,
    project_gradient_candidates,
    refuse_graph_cache,
)
from kamerton_python_shared.parameters.registry_storage import ParameterRegistryAdmission

from kamerton_triton.configuration import (
    AdmittedConfiguration,
    ConfigurationError,
    LossIdentity,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_triton.data_type import ElementDataType, TensorView, TensorViewError
from kamerton_triton.kernels import KernelError, KernelErrorCode, KernelExecutionScope
from kamerton_triton.kernels._nonfinite import (
    begin_nonfinite_phase,
    complete_nonfinite_phase,
)

from ._configuration import ConfigurationAuthenticationError, reauthenticate_configuration
from ._execution_route import (
    UnsupportedExecutionRouteError,
    compute_element_dtype,
    require_execution_route,
)
from ._owned_tensor import (
    BorrowedTensorEpoch,
    BorrowedTensorMutationError,
    EngineDevice,
    OwnedTensorAuthenticationError,
    storage_identities,
    validate_finite_outputs,
    validate_fresh_compute_output,
    validate_fresh_fp32_output,
)
from .backward import (
    _execute_backward,
)
from .cache._backward_cache import create_backward_working_cache
from .cache.activation_cache import (
    ActivationCache,
    ActivationCacheAuthenticationError,
    _retained_views,
    claim_activation_cache,
    require_activation_cache,
)
from .errors import GraphBackwardError, GraphBackwardErrorCode
from .forward import ForwardResult
from .parameters.gradient_registry import (
    GradientRegistry,
    GradientRegistryAuthenticationError,
    _GradientRegistryCandidate,
)
from .parameters.parameter_registry import (
    ParameterRegistry,
    ParameterRegistryAuthenticationError,
    reauthenticate_parameter_registry,
)


@final
class BackwardResult(BackwardResultFields[TensorView, GradientRegistry]):
    """One complete loss, input gradient, and canonical parameter-gradient registry."""

    __slots__ = ("_gradient_registry", "_input_gradient", "_loss")
    _immutability_message: ClassVar[str] = "BackwardResult is immutable"

    def __init__(self) -> None:
        raise TypeError("BackwardResult values are created only by engine.backward")

    @classmethod
    def _create(
        cls,
        loss: TensorView,
        input_gradient: TensorView,
        gradient_registry: GradientRegistry,
        configuration: AdmittedConfiguration,
        borrowed: BorrowedTensorEpoch,
    ) -> BackwardResult:
        if type(gradient_registry) is not GradientRegistry:
            raise OwnedTensorAuthenticationError("backward result requires an exact registry")
        gradient_views = tuple(entry.tensor_view for entry in gradient_registry)
        occupied = storage_identities((*borrowed.views, *gradient_views), borrowed.operations)
        device = EngineDevice(borrowed.views[0], borrowed.operations)
        validate_fresh_fp32_output(loss, (), device, occupied, "graph loss")
        validate_fresh_compute_output(
            input_gradient,
            (
                (
                    configuration.require_workload().batch_size,
                    configuration.model_configuration.input_width,
                ),
                compute_element_dtype(configuration),
            ),
            device,
            occupied,
            "graph input gradient",
        )
        validate_finite_outputs((loss, input_gradient), "backward result")
        result = object.__new__(cls)
        object.__setattr__(result, "_loss", loss)
        object.__setattr__(result, "_input_gradient", input_gradient)
        object.__setattr__(result, "_gradient_registry", gradient_registry)
        return result


def _refuse(code: GraphBackwardErrorCode, message: str) -> Never:
    raise GraphBackwardError(code, message)


def _admit_configuration(configuration: AdmittedConfiguration) -> AdmittedConfiguration:
    try:
        admitted = reauthenticate_configuration(configuration)
        admitted.require_workload(loss_required=True)
    except (ConfigurationAuthenticationError, ConfigurationError) as error:
        raise GraphBackwardError(
            GraphBackwardErrorCode.INVALID_CONFIGURATION,
            "engine.backward could not reauthenticate the configuration",
        ) from error
    try:
        require_execution_route(admitted)
    except UnsupportedExecutionRouteError as error:
        raise GraphBackwardError(
            GraphBackwardErrorCode.UNSUPPORTED_EXECUTION_ROUTE,
            "engine.backward requires an implemented compute-storage route",
        ) from error
    return admitted


_parameter_registry_admission = ParameterRegistryAdmission[
    ParameterRegistry, ParameterShapePlan, TensorView
](
    reauthenticate_parameter_registry,
    ParameterRegistryAuthenticationError,
    partial(GraphBackwardError, GraphBackwardErrorCode.INVALID_PARAMETER_REGISTRY),
    "engine.backward parameters no longer match the admitted configuration",
)


def _require_parameters(
    configuration: AdmittedConfiguration, parameters: ParameterRegistry
) -> tuple[TensorView, ...]:
    return _parameter_registry_admission.require(
        parameters, lambda: plan_parameter_shapes(configuration.model_configuration)
    )


_stale_graph_cache = partial(
    KernelError,
    KernelErrorCode.STALE_OR_MISSING_CACHE,
    "backward requires one unconsumed matching graph activation cache",
)


def _require_forward_cache(
    configuration: AdmittedConfiguration,
    parameters: ParameterRegistry,
    forward_result: ForwardResult,
) -> tuple[ActivationCache, KernelExecutionScope]:
    if type(forward_result) is not ForwardResult:
        _refuse(
            GraphBackwardErrorCode.INVALID_FORWARD_RESULT,
            "engine.backward requires an exact ForwardResult",
        )
    try:
        cache = forward_result.require_retained_cache(ActivationCache, _stale_graph_cache)
        scope = KernelExecutionScope(cache.batch_identity, parameters.parameter_generation_id)
        return (
            require_activation_cache(
                cache,
                configuration.configuration_sha256,
                scope,
                parameters,
            ),
            scope,
        )
    except KernelError:
        raise
    except (AttributeError, RuntimeError, TypeError, ValueError):
        refuse_graph_cache(_stale_graph_cache)


def _require_target(
    configuration: AdmittedConfiguration,
    target: TensorView,
    device: EngineDevice,
) -> None:
    model = configuration.model_configuration
    workload = configuration.require_workload(loss_required=True)
    if type(target) is not TensorView:
        _refuse(GraphBackwardErrorCode.INVALID_TARGET, "graph target must be an exact TensorView")
    operations = device.operations
    try:
        operations.reauthenticate_view(target)
    except (AttributeError, TypeError, TensorViewError) as error:
        raise GraphBackwardError(
            GraphBackwardErrorCode.INVALID_TARGET,
            "graph target no longer matches its admitted storage",
        ) from error
    expected = (
        ((workload.batch_size, model.output_width), ElementDataType.FP32)
        if workload.loss_identity is LossIdentity.MEAN_SQUARED_ERROR
        else ((workload.batch_size,), ElementDataType.UINT32)
    )
    if (
        target.descriptor.shape_dimensions != expected[0]
        or target.descriptor.element_dtype
        not in (
            (expected[1], compute_element_dtype(configuration))
            if workload.loss_identity is LossIdentity.MEAN_SQUARED_ERROR
            else (expected[1],)
        )
        or operations.requires_grad(target)
    ):
        _refuse(
            GraphBackwardErrorCode.INVALID_TARGET,
            "graph target shape, dtype, or autograd state differs from its configured loss",
        )
    if not operations.has_executable_gpu_device(target):
        _refuse(
            GraphBackwardErrorCode.GPU_DEVICE_UNAVAILABLE,
            "engine.backward requires an executable GPU target",
        )
    if not operations.same_device(device.anchor, target):
        _refuse(
            GraphBackwardErrorCode.DEVICE_MISMATCH,
            "graph target and forward result must inhabit one GPU device",
        )


def _publish_result(
    parameters: ParameterRegistry,
    configuration: AdmittedConfiguration,
    computation: GraphBackwardComputation[TensorView],
    borrowed: BorrowedTensorEpoch,
    scope: KernelExecutionScope,
) -> BackwardResult:
    model = configuration.model_configuration
    try:
        registry = GradientRegistry._create(
            parameters,
            project_gradient_candidates(
                model, computation, _GradientRegistryCandidate, GradientRegistryAuthenticationError
            ),
            borrowed.views,
            configuration.configuration_sha256,
            scope,
        )
        return BackwardResult._create(
            computation.selected_loss.loss,
            computation.input_projection.input_gradient,
            registry,
            configuration,
            borrowed,
        )
    except (
        AttributeError,
        GradientRegistryAuthenticationError,
        OwnedTensorAuthenticationError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        raise GraphBackwardError(
            GraphBackwardErrorCode.RESULT_PUBLICATION_FAILED,
            "engine.backward refused its incomplete or invalid result candidate",
        ) from error


def backward(
    configuration: AdmittedConfiguration,
    parameters: ParameterRegistry,
    forward_result: ForwardResult,
    target: TensorView,
) -> BackwardResult:
    """Compute and atomically publish one complete GRAPH-001 backward result."""

    admitted = _admit_configuration(configuration)
    parameter_views = _require_parameters(admitted, parameters)
    original_cache, scope = _require_forward_cache(admitted, parameters, forward_result)
    operations = parameters.device_operations
    _require_target(admitted, target, EngineDevice(original_cache.output, operations))
    borrowed_views = (*parameter_views, *_retained_views(original_cache), target)
    borrowed_epoch = BorrowedTensorEpoch.capture(borrowed_views, operations)
    try:
        working_cache = create_backward_working_cache(
            original_cache,
            admitted.configuration_sha256,
            admitted,
            scope,
            parameters,
        )
    except ActivationCacheAuthenticationError as error:
        raise GraphBackwardError(
            GraphBackwardErrorCode.RESULT_PUBLICATION_FAILED,
            "engine.backward could not create its private cache transaction",
        ) from error
    finite_phase = begin_nonfinite_phase(original_cache.output)
    computation = _execute_backward(
        admitted,
        working_cache.compute_parameters,
        working_cache,
        target,
        finite_phase,
    )
    complete_nonfinite_phase(finite_phase, "engine.backward")
    publication = _publish_result(
        parameters,
        admitted,
        computation,
        borrowed_epoch,
        scope,
    )
    try:
        borrowed_epoch.require_unchanged()
    except BorrowedTensorMutationError as error:
        raise GraphBackwardError(
            GraphBackwardErrorCode.BORROWED_VALUE_CHANGED,
            "engine.backward borrowed values changed before atomic publication",
        ) from error
    require_unchanged_parameter_generation(
        lambda: _require_parameters(admitted, parameters),
        lambda: parameters.parameter_generation_id,
        (parameter_views, scope.parameter_generation_id),
        lambda: GraphBackwardError(
            GraphBackwardErrorCode.BORROWED_VALUE_CHANGED,
            "parameter registry structure changed during engine.backward",
        ),
    )
    claim_activation_cache(
        original_cache,
        admitted.configuration_sha256,
        scope,
        parameters,
    )
    return publication
