"""Shared authenticated boundary for complete-graph JAX differentiation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Never, cast

import jax
from kamerton_python_shared.data_type.storage import require_unchanged_parameter_generation
from kamerton_python_shared.graph.records import refuse_graph_cache
from kamerton_python_shared.parameters.registry_storage import ParameterRegistryAdmission

from kamerton_jax.configuration import (
    ConfigurationRecord,
    ModelConfiguration,
    ParameterShapePlan,
    WorkloadConfiguration,
    plan_parameter_shapes,
)
from kamerton_jax.data_type import (
    ElementDataType,
    NormalizedLayoutTransform,
    TensorView,
    TensorViewClass,
    TensorViewError,
)
from kamerton_jax.kernels import KernelError, KernelErrorCode
from kamerton_jax.kernels._finiteness import _all_finite
from kamerton_jax.kernels.storage_port import tensor_storage_operations

from .._backward_result import BackwardResult
from .._configuration import (
    AdmittedGraphConfiguration,
    GraphConfigurationRefusals,
    admit_graph_configuration,
)
from .._finite_status import require_finite_status
from .._owned_tensor import BatchOutputFiniteStatus, OwnedTensorAuthenticationError
from ..cache.activation_cache import (
    ActivationCache,
    _retained_views,
    claim_activation_cache,
    require_activation_cache,
)
from ..errors import GraphBackwardError, GraphBackwardErrorCode
from ..forward import ForwardResult
from ..parameters.gradient_registry import (
    GradientRegistry,
    GradientRegistryAuthenticationError,
    _GradientPublicationScope,
    _GradientRegistryCandidate,
)
from ..parameters.parameter_registry import (
    ParameterRegistry,
    ParameterRegistryAuthenticationError,
    reauthenticate_parameter_registry,
)

_STORAGE_OPERATIONS = tensor_storage_operations()

type ParameterArrays = tuple[jax.Array, ...]


def _refuse(code: GraphBackwardErrorCode, message: str) -> Never:
    raise GraphBackwardError(code, message)


_CONFIGURATION_REFUSALS = GraphConfigurationRefusals(
    error_type=GraphBackwardError,
    invalid_configuration_code=GraphBackwardErrorCode.INVALID_CONFIGURATION,
    unsupported_route_code=GraphBackwardErrorCode.UNSUPPORTED_EXECUTION_ROUTE,
)


def _admit_configuration(configuration: ConfigurationRecord) -> AdmittedGraphConfiguration:
    return admit_graph_configuration(
        configuration,
        operation="engine.backward",
        loss_required=True,
        refusals=_CONFIGURATION_REFUSALS,
    )


_parameter_registry_admission = ParameterRegistryAdmission[
    ParameterRegistry, ParameterShapePlan, TensorView
](
    reauthenticate_parameter_registry,
    ParameterRegistryAuthenticationError,
    partial(GraphBackwardError, GraphBackwardErrorCode.INVALID_PARAMETER_REGISTRY),
    "engine.backward parameters no longer match the configuration",
)


def _require_parameters(
    configuration: ConfigurationRecord, parameters: ParameterRegistry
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
    configuration_sha256: str,
    parameters: ParameterRegistry,
    forward_result: ForwardResult,
) -> ActivationCache:
    if type(forward_result) is not ForwardResult:
        _refuse(
            GraphBackwardErrorCode.INVALID_FORWARD_RESULT,
            "engine.backward requires an exact ForwardResult",
        )
    try:
        activation_cache = forward_result.require_retained_cache(
            ActivationCache, _stale_graph_cache
        )
        return require_activation_cache(
            activation_cache,
            configuration_sha256,
            parameters,
            activation_cache.batch_identity,
        )
    except KernelError:
        raise
    except AttributeError, RuntimeError, TypeError, ValueError:
        refuse_graph_cache(_stale_graph_cache)


def _require_target(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    target: TensorView,
    device_anchor: TensorView,
) -> None:
    if type(target) is not TensorView:
        _refuse(GraphBackwardErrorCode.INVALID_TARGET, "graph target must be an exact TensorView")
    try:
        _STORAGE_OPERATIONS.reauthenticate_view(target)
    except (AttributeError, TypeError, TensorViewError) as error:
        raise GraphBackwardError(
            GraphBackwardErrorCode.INVALID_TARGET,
            "graph target no longer matches its admitted storage",
        ) from error
    expected = (
        ((workload.batch_size, model.output_width), ElementDataType.FP32)
        if workload.loss_identity == "mean_squared_error"
        else ((workload.batch_size,), ElementDataType.UINT32)
    )
    descriptor = target.descriptor
    if (
        descriptor.shape_dimensions != expected[0]
        or descriptor.element_dtype is not expected[1]
        or descriptor.view_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
    ):
        _refuse(
            GraphBackwardErrorCode.INVALID_TARGET,
            "graph target shape, dtype, or layout differs from its configured loss",
        )
    device = _STORAGE_OPERATIONS.selected_execution_device()
    if not _STORAGE_OPERATIONS.is_route_device(target):
        _refuse(
            GraphBackwardErrorCode(device.unavailable_code),
            f"engine.backward requires an executable {device.storage_name} target",
        )
    if not _STORAGE_OPERATIONS.same_device(device_anchor, target):
        _refuse(
            GraphBackwardErrorCode.DEVICE_MISMATCH,
            f"graph target and forward result must inhabit one {device.storage_name} device",
        )


def _reauthenticate_borrowed_views(views: tuple[TensorView, ...]) -> None:
    try:
        for view in views:
            _STORAGE_OPERATIONS.reauthenticate_view(view)
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        raise GraphBackwardError(
            GraphBackwardErrorCode.BORROWED_VALUE_CHANGED,
            "engine.backward borrowed values changed before atomic publication",
        ) from error


@dataclass(frozen=True, slots=True)
class DifferentiationRequest:
    """Authenticated immutable inputs retained until atomic result publication."""

    configuration: ConfigurationRecord
    configuration_sha256: str
    model: ModelConfiguration
    workload: WorkloadConfiguration
    parameters: ParameterRegistry
    parameter_views: tuple[TensorView, ...]
    parameter_generation_id: str
    activation_cache: ActivationCache
    target: TensorView
    borrowed_views: tuple[TensorView, ...]


def prepare_differentiation(
    configuration: ConfigurationRecord,
    parameters: ParameterRegistry,
    forward_result: ForwardResult,
    target: TensorView,
) -> DifferentiationRequest:
    """Authenticate inputs and one-use cache authority for engine.backward."""

    admitted_configuration = _admit_configuration(configuration)
    admitted = admitted_configuration.configuration
    configuration_sha256 = admitted_configuration.configuration_sha256
    parameter_views = _require_parameters(admitted, parameters)
    parameter_generation_id = parameters.parameter_generation_id
    activation_cache = _require_forward_cache(
        configuration_sha256,
        parameters,
        forward_result,
    )
    workload = admitted_configuration.workload
    _require_target(admitted.model_configuration, workload, target, activation_cache.output)
    borrowed_views = (*parameter_views, *_retained_views(activation_cache), target)
    return DifferentiationRequest(
        admitted,
        configuration_sha256,
        admitted.model_configuration,
        workload,
        parameters,
        parameter_views,
        parameter_generation_id,
        activation_cache,
        target,
        borrowed_views,
    )


def array_inputs(
    request: DifferentiationRequest,
) -> tuple[ParameterArrays, jax.Array, jax.Array]:
    """Borrow exact JAX arrays only behind the authenticated engine boundary."""

    parameter_arrays = tuple(
        _STORAGE_OPERATIONS.logical_array(view) for view in request.parameter_views
    )
    input_array = _STORAGE_OPERATIONS.logical_array(request.activation_cache.input_tensor)
    target_array = _STORAGE_OPERATIONS.logical_array(request.target)
    return parameter_arrays, input_array, target_array


def differentiation_result_finite(
    forward_finite: jax.Array,
    parameter_gradients: ParameterArrays,
    input_gradient: jax.Array,
) -> jax.Array:
    """Aggregate defined graph checks and every externally visible gradient on device."""

    finite = forward_finite & _all_finite(input_gradient)
    for gradient in parameter_gradients:
        finite = finite & _all_finite(gradient)
    return finite


def _require_finite(finite: jax.Array) -> None:
    require_finite_status(
        finite,
        "full-graph differentiation encountered a nonfinite defined intermediate",
        "full-graph non-finite-status authentication failed",
    )


def _publish_result(
    request: DifferentiationRequest,
    loss: jax.Array,
    parameter_gradients: ParameterArrays,
    input_gradient: jax.Array,
    *,
    batch_finite_checks: bool = False,
) -> BackwardResult:
    if len(parameter_gradients) != len(request.parameter_views):
        raise GradientRegistryAuthenticationError(
            "differentiation configuration returned an incomplete parameter gradient tuple"
        )
    copied_arrays = tuple(
        _STORAGE_OPERATIONS.fresh_device_copy(array)
        for array in (loss, input_gradient, *parameter_gradients)
    )
    # All copies are enqueued first; one pytree wait closes their publication boundary.
    wait = cast(Callable[[tuple[jax.Array, ...]], tuple[jax.Array, ...]], jax.block_until_ready)
    wait(copied_arrays)
    loss_view, input_gradient_view, *fresh_gradients = (
        _STORAGE_OPERATIONS.admit_array(array, NormalizedLayoutTransform.identity(array.ndim))
        for array in copied_arrays
    )
    gradient_views = tuple(fresh_gradients)
    candidates = tuple(
        _GradientRegistryCandidate(entry.name.canonical_name, gradient)
        for entry, gradient in zip(request.parameters, gradient_views, strict=True)
    )
    scope = _GradientPublicationScope(
        request.borrowed_views,
        request.configuration_sha256,
        request.activation_cache.batch_identity,
        BatchOutputFiniteStatus((loss_view, input_gradient_view, *gradient_views))
        if batch_finite_checks
        else None,
    )
    registry = GradientRegistry._create(request.parameters, candidates, scope)
    return BackwardResult._create(
        loss_view,
        input_gradient_view,
        registry,
        (
            (request.workload.batch_size, request.model.input_width),
            request.activation_cache.input_tensor.descriptor.element_dtype,
        ),
        scope,
    )


def publish_and_claim(
    request: DifferentiationRequest,
    loss: jax.Array,
    parameter_gradients: ParameterArrays,
    input_gradient: jax.Array,
    finite: jax.Array,
) -> BackwardResult:
    """Publish complete fresh gradients, then consume graph authority exactly once."""

    _require_finite(finite)
    try:
        result = _publish_result(
            request, loss, parameter_gradients, input_gradient, batch_finite_checks=True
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
            "gradient configuration refused its incomplete or invalid result candidate",
        ) from error
    claim_prepared_differentiation(request)
    return result


def claim_prepared_differentiation(request: DifferentiationRequest) -> None:
    """Finish the existing one-use transaction after all private outputs authenticate."""
    _reauthenticate_borrowed_views(request.borrowed_views)
    require_unchanged_parameter_generation(
        lambda: _require_parameters(request.configuration, request.parameters),
        lambda: request.parameters.parameter_generation_id,
        (request.parameter_views, request.parameter_generation_id),
        lambda: GraphBackwardError(
            GraphBackwardErrorCode.BORROWED_VALUE_CHANGED,
            "parameter registry structure changed during engine.backward",
        ),
    )
    require_activation_cache(
        request.activation_cache,
        request.configuration_sha256,
        request.parameters,
        request.activation_cache.batch_identity,
    )
    claim_activation_cache(
        request.activation_cache,
        request.configuration_sha256,
        request.parameters,
        request.activation_cache.batch_identity,
    )
