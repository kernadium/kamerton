"""Genuine no-retain graph execution with independently requested scalar loss."""

from dataclasses import dataclass

from kamerton_triton import kernels
from kamerton_triton.configuration import AdmittedConfiguration, LossIdentity
from kamerton_triton.data_type import ElementDataType, TensorView, TensorViewError
from kamerton_triton.kernels import KernelExecutionScope
from kamerton_triton.kernels._nonfinite import (
    begin_nonfinite_phase,
    complete_nonfinite_phase,
)

from .._execution_route import compute_element_dtype
from .._owned_tensor import (
    BorrowedTensorEpoch,
    BorrowedTensorMutationError,
    EngineDevice,
    OwnedTensorAuthenticationError,
    storage_identities,
    validate_fresh_compute_output,
    validate_fresh_fp32_output,
)
from ..cache.activation_cache import require_activation_cache
from ..cache.cache_inventory import cache_views
from ..errors import GraphForwardError, GraphForwardErrorCode
from ..forward import (
    ForwardResult,
    _admit_forward_configuration,
    _ForwardExecution,
    _output_forward,
    _project,
    _require_batch_identity,
    _require_input,
    _require_registry,
)
from ..parameters._compute_parameters import create_compute_parameters
from ..parameters.parameter_registry import ParameterRegistry


@dataclass(frozen=True, slots=True)
class PredictionResult:
    """Only graph output and optional scalar loss; never backward intermediates."""

    output: TensorView
    loss: TensorView | None


def _require_target(
    configuration: AdmittedConfiguration, target: TensorView | None, device: EngineDevice
) -> None:
    workload = configuration.require_workload()
    if (target is not None) != (workload.loss_identity is not None):
        raise GraphForwardError(
            GraphForwardErrorCode.INVALID_TARGET,
            "prediction target presence must match the configured loss identity",
        )
    if target is None:
        return
    if type(target) is not TensorView:
        raise GraphForwardError(GraphForwardErrorCode.INVALID_TARGET, "target is not a TensorView")
    operations = device.operations
    try:
        operations.reauthenticate_view(target)
    except (AttributeError, TypeError, TensorViewError) as error:
        raise GraphForwardError(
            GraphForwardErrorCode.INVALID_TARGET, "prediction target storage binding changed"
        ) from error
    shape, dtype = (
        (
            (workload.batch_size, configuration.model_configuration.output_width),
            ElementDataType.FP32,
        )
        if workload.loss_identity is LossIdentity.MEAN_SQUARED_ERROR
        else ((workload.batch_size,), ElementDataType.UINT32)
    )
    if (
        target.descriptor.shape_dimensions != shape
        or target.descriptor.element_dtype is not dtype
        or operations.requires_grad(target)
    ):
        raise GraphForwardError(
            GraphForwardErrorCode.INVALID_TARGET, "prediction requires the declared source target"
        )
    if not operations.same_device(device.anchor, target):
        raise GraphForwardError(GraphForwardErrorCode.DEVICE_MISMATCH, "target device differs")


def _predict_block(
    execution: _ForwardExecution, residual_stream: TensorView, block_number: int
) -> TensorView:
    parameters = execution.registry
    phase = execution.finite_phase
    operations = execution.device_operations
    prefix = f"blocks.{block_number:08d}."
    normalized = kernels.rms_norm_value(
        residual_stream,
        parameters[prefix + "normalization_scale"].tensor_view,
        execution.model.rms_epsilon,
        _finite_phase=phase,
    )
    up_projection = _project(
        normalized, parameters[prefix + "up_projection.weight"].tensor_view, phase, operations
    )
    gate_projection = _project(
        normalized, parameters[prefix + "gate_projection.weight"].tensor_view, phase, operations
    )
    gated_activation = kernels.swiglu_value(up_projection, gate_projection, _finite_phase=phase)
    block_delta = _project(
        gated_activation,
        parameters[prefix + "down_projection.weight"].tensor_view,
        phase,
        operations,
    )
    return kernels.residual_forward(
        residual_stream, block_delta, _finite_phase=phase
    ).next_residual_stream


def _predict_output(execution: _ForwardExecution, input_tensor: TensorView) -> TensorView:
    phase = execution.finite_phase
    compute_input = kernels.dtype_conversion(
        input_tensor, compute_element_dtype(execution.configuration), _finite_phase=phase
    ).result
    residual_stream = _project(
        compute_input,
        execution.registry["input_projection.weight"].tensor_view,
        phase,
        execution.device_operations,
    )
    for block_number in range(execution.model.block_count):
        residual_stream = _predict_block(execution, residual_stream, block_number)
    normalized = kernels.rms_norm_value(
        residual_stream,
        execution.registry["final_normalization.normalization_scale"].tensor_view,
        execution.model.rms_epsilon,
        _finite_phase=phase,
    )
    return _output_forward(execution, normalized)


def _predict_loss(
    execution: _ForwardExecution, output: TensorView, target: TensorView | None
) -> TensorView | None:
    if target is None:
        return None
    phase = execution.finite_phase
    if execution.configuration.require_workload().loss_identity is LossIdentity.MEAN_SQUARED_ERROR:
        compute_target = kernels.dtype_conversion(
            target, output.descriptor.element_dtype, _finite_phase=phase
        ).result
        return kernels.mean_squared_error_value(output, compute_target, _finite_phase=phase)
    return kernels.softmax_cross_entropy_value(output, target, _finite_phase=phase)


def _publish_prediction(
    configuration: AdmittedConfiguration,
    borrowed: BorrowedTensorEpoch,
    output: TensorView,
    loss: TensorView | None,
) -> PredictionResult:
    try:
        borrowed.require_unchanged()
        occupied = {view.descriptor.storage_identity for view in borrowed.views}
        shape = (
            configuration.require_workload().batch_size,
            configuration.model_configuration.output_width,
        )
        validate_fresh_compute_output(
            output,
            (shape, compute_element_dtype(configuration)),
            EngineDevice(borrowed.views[0], borrowed.operations),
            occupied,
            "prediction output",
        )
        if loss is not None:
            loss_device = EngineDevice(output, borrowed.operations)
            validate_fresh_fp32_output(loss, (), loss_device, occupied, "prediction loss")
        return PredictionResult(output, loss)
    except BorrowedTensorMutationError as error:
        raise GraphForwardError(
            GraphForwardErrorCode.BORROWED_VALUE_CHANGED, "prediction operands changed"
        ) from error
    except (OwnedTensorAuthenticationError, TensorViewError, TypeError, ValueError) as error:
        raise GraphForwardError(
            GraphForwardErrorCode.RESULT_PUBLICATION_FAILED,
            "prediction output authentication failed",
        ) from error


def _execute_prediction(
    execution: _ForwardExecution,
    input_tensor: TensorView,
    target: TensorView | None,
    borrowed: BorrowedTensorEpoch,
    phase_identity: str,
) -> PredictionResult:
    """Execute, complete and publish once; cold/resident owners retain preparation custody."""
    output = _predict_output(execution, input_tensor)
    loss = _predict_loss(execution, output, target)
    complete_nonfinite_phase(execution.finite_phase, phase_identity)
    # GRAPH-001: input/head projections and three matrix products per block.
    if execution.finite_phase.projection_count != 2 + 3 * execution.model.block_count:
        raise GraphForwardError(
            GraphForwardErrorCode.RESULT_PUBLICATION_FAILED,
            "prediction did not execute every graph projection",
        )
    return _publish_prediction(execution.configuration, borrowed, output, loss)


def predict(
    configuration: AdmittedConfiguration,
    parameters: ParameterRegistry,
    input_tensor: TensorView,
    *,
    target: TensorView | None,
    batch_identity: str,
) -> PredictionResult:
    """Execute output-only or output/loss without constructing any backward cache."""

    admitted = _admit_forward_configuration(configuration)
    checked_batch = _require_batch_identity(batch_identity)
    parameter_views = _require_registry(admitted, parameters)
    operations = parameters.device_operations
    _require_input(admitted, input_tensor, EngineDevice(parameter_views[0], operations))
    _require_target(admitted, target, EngineDevice(input_tensor, operations))
    borrowed = BorrowedTensorEpoch.capture(
        (*parameter_views, input_tensor, *((target,) if target is not None else ())),
        operations,
    )
    phase = begin_nonfinite_phase(input_tensor)
    compute = create_compute_parameters(parameters, compute_element_dtype(admitted), phase)
    execution = _ForwardExecution(
        admitted.configuration_sha256,
        admitted,
        compute,
        KernelExecutionScope(checked_batch, parameters.parameter_generation_id),
        phase,
        operations,
    )
    return _execute_prediction(execution, input_tensor, target, borrowed, "engine.predict")


def loss_from_forward(
    configuration: AdmittedConfiguration,
    parameters: ParameterRegistry,
    result: ForwardResult,
    target: TensorView,
) -> TensorView:
    """Evaluate the optional scalar loss without recomputing or consuming retained forward state."""

    admitted = _admit_forward_configuration(configuration)
    cache = result.activation_cache
    scope = KernelExecutionScope(cache.batch_identity, parameters.parameter_generation_id)
    require_activation_cache(cache, admitted.configuration_sha256, scope, parameters)
    _require_target(admitted, target, EngineDevice(cache.output, parameters.device_operations))
    parameter_views = _require_registry(admitted, parameters)
    borrowed = BorrowedTensorEpoch.capture(
        (*parameter_views, *cache_views(cache).values(), target), parameters.device_operations
    )
    phase = begin_nonfinite_phase(cache.output)
    execution = _ForwardExecution(
        admitted.configuration_sha256,
        admitted,
        cache.compute_parameters,
        scope,
        phase,
        parameters.device_operations,
    )
    loss = _predict_loss(execution, cache.output, target)
    complete_nonfinite_phase(phase, "engine.forward.loss")
    if loss is None:
        raise GraphForwardError(
            GraphForwardErrorCode.RESULT_PUBLICATION_FAILED, "forward scalar loss is missing"
        )
    try:
        borrowed.require_unchanged()
        validate_fresh_fp32_output(
            loss,
            (),
            EngineDevice(cache.output, parameters.device_operations),
            storage_identities(borrowed.views, parameters.device_operations),
            "forward loss",
        )
    except BorrowedTensorMutationError as error:
        raise GraphForwardError(
            GraphForwardErrorCode.BORROWED_VALUE_CHANGED, "forward loss operands changed"
        ) from error
    except (OwnedTensorAuthenticationError, TensorViewError, TypeError, ValueError) as error:
        raise GraphForwardError(
            GraphForwardErrorCode.RESULT_PUBLICATION_FAILED, "forward loss authentication failed"
        ) from error
    require_activation_cache(cache, admitted.configuration_sha256, scope, parameters)
    return loss
