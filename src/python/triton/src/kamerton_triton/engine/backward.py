"""Dependency-ordered private composition for Triton graph backward."""

from __future__ import annotations

from kamerton_python_shared.graph.records import (
    BackwardComputationRecord,
    BlockBackwardRecord,
    BlocksBackwardRecord,
    FinalNormalizationBackwardRecord,
    GraphBackwardComputation,
    InputProjectionBackwardRecord,
    OutputHeadBackwardRecord,
    ProjectionBackwardRecord,
    SelectedLossBackwardRecord,
)

from kamerton_triton import kernels
from kamerton_triton.configuration import (
    AdmittedConfiguration,
    LossIdentity,
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_triton.data_type import TensorView
from kamerton_triton.kernels import KernelExecutionScope
from kamerton_triton.kernels._nonfinite import NonfinitePhase
from kamerton_triton.kernels.dense import dense as dense_kernels

from ._owned_tensor import EngineDeviceOperations
from .cache.activation_cache import ActivationCache, BlockActivationCacheEntry
from .parameters._compute_parameters import ComputeParameterRegistry
from .parameters.parameter_registry import ParameterRegistry


def _execution_scope(activation_cache: ActivationCache) -> KernelExecutionScope:
    return KernelExecutionScope(
        activation_cache.batch_identity,
        activation_cache.parameter_generation_id,
    )


def _unit_loss_gradient(reference: TensorView, operations: EngineDeviceOperations) -> TensorView:
    tensor = operations.bind_fp32_scalar(reference, 1.0)
    return operations.admit_contiguous_tensor(tensor)


def _backward_selected_loss(
    workload: WorkloadConfiguration,
    activation_cache: ActivationCache,
    target: TensorView,
    *,
    _finite_phase: NonfinitePhase | None = None,
    device_operations: EngineDeviceOperations,
) -> SelectedLossBackwardRecord[TensorView]:
    """Evaluate and reverse exactly the configured GRAPH-001 loss."""

    output = activation_cache.output
    scope = _execution_scope(activation_cache)
    loss_gradient = _unit_loss_gradient(output, device_operations)
    if workload.loss_identity is LossIdentity.MEAN_SQUARED_ERROR:
        if target.descriptor.element_dtype is not output.descriptor.element_dtype:
            target = kernels.dtype_conversion(
                target, output.descriptor.element_dtype, _finite_phase=_finite_phase
            ).result
        forward = kernels.mean_squared_error_forward(
            output,
            target,
            scope,
            _finite_phase=_finite_phase,
        )
        backward = kernels.mean_squared_error_backward(
            forward.cache,
            loss_gradient,
            scope,
            _finite_phase=_finite_phase,
        )
        return SelectedLossBackwardRecord(forward.loss, backward.prediction_gradient)
    if workload.loss_identity is LossIdentity.SOFTMAX_CROSS_ENTROPY:
        forward_softmax = kernels.softmax_cross_entropy_forward(
            output,
            target,
            scope,
            _finite_phase=_finite_phase,
        )
        backward_softmax = kernels.softmax_cross_entropy_backward(
            forward_softmax.cache,
            loss_gradient,
            scope,
            _finite_phase=_finite_phase,
        )
        return SelectedLossBackwardRecord(
            forward_softmax.loss,
            backward_softmax.logits_gradient,
        )
    raise ValueError("graph loss identity is outside the closed registry")


def _backward_final_normalization(
    activation_cache: ActivationCache,
    output_head: OutputHeadBackwardRecord[TensorView],
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> FinalNormalizationBackwardRecord[TensorView]:
    """Reverse final RMSNorm from the existing output-head input gradient."""

    result = kernels.rms_norm_backward(
        activation_cache.final_normalization.normalization,
        output_head.normalized_gradient,
        _execution_scope(activation_cache),
        _finite_phase=_finite_phase,
    )
    return FinalNormalizationBackwardRecord(
        result.input_gradient,
        result.normalization_scale_gradient,
    )


def _backward_projection(
    input_tensor: TensorView,
    weight: TensorView,
    result_gradient: TensorView,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> ProjectionBackwardRecord[TensorView]:
    input_gradient = kernels.matrix_multiplication(
        result_gradient,
        weight,
        _finite_phase=_finite_phase,
    ).result
    weight_gradient = dense_kernels._weight_gradient_product(
        input_tensor,
        result_gradient,
        _finite_phase=_finite_phase,
    ).result
    return ProjectionBackwardRecord(input_gradient, weight_gradient)


def _backward_block(
    parameters: ParameterRegistry | ComputeParameterRegistry,
    block: BlockActivationCacheEntry,
    next_residual_gradient: TensorView,
    scope: KernelExecutionScope,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> BlockBackwardRecord[TensorView]:
    prefix = f"blocks.{block.block_number:08d}."
    residual = kernels.residual_backward(
        next_residual_gradient,
        _finite_phase=_finite_phase,
    )
    down = _backward_projection(
        block.gated_activation,
        parameters[prefix + "down_projection.weight"].tensor_view,
        residual.down_projection_gradient,
        _finite_phase=_finite_phase,
    )
    gated_branch = kernels.swiglu_backward(
        block.swiglu,
        down.input_gradient,
        scope,
        _finite_phase=_finite_phase,
    )
    up = _backward_projection(
        block.normalized,
        parameters[prefix + "up_projection.weight"].tensor_view,
        gated_branch.up_projection_gradient,
        _finite_phase=_finite_phase,
    )
    gate = _backward_projection(
        block.normalized,
        parameters[prefix + "gate_projection.weight"].tensor_view,
        gated_branch.gate_gradient,
        _finite_phase=_finite_phase,
    )
    normalized_gradient = kernels.residual_forward(
        up.input_gradient,
        gate.input_gradient,
        _finite_phase=_finite_phase,
    ).next_residual_stream
    normalization = kernels.rms_norm_backward(
        block.normalization,
        normalized_gradient,
        scope,
        _finite_phase=_finite_phase,
    )
    residual_gradient = kernels.residual_forward(
        residual.residual_stream_gradient,
        normalization.input_gradient,
        _finite_phase=_finite_phase,
    ).next_residual_stream
    return BlockBackwardRecord(
        block.block_number,
        residual_gradient,
        normalization.normalization_scale_gradient,
        up.weight_gradient,
        gate.weight_gradient,
        down.weight_gradient,
    )


def _backward_blocks(
    parameters: ParameterRegistry | ComputeParameterRegistry,
    activation_cache: ActivationCache,
    final_normalization: FinalNormalizationBackwardRecord[TensorView],
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> BlocksBackwardRecord[TensorView, BlockBackwardRecord[TensorView]]:
    """Reverse every retained block while preserving canonical gradient order."""

    residual_gradient = final_normalization.residual_gradient
    scope = _execution_scope(activation_cache)
    reverse_results: list[BlockBackwardRecord[TensorView]] = []
    for block in reversed(activation_cache.blocks):
        result = _backward_block(
            parameters,
            block,
            residual_gradient,
            scope,
            _finite_phase=_finite_phase,
        )
        reverse_results.append(result)
        residual_gradient = result.residual_gradient
    return BlocksBackwardRecord(
        residual_gradient,
        tuple(reversed(reverse_results)),
    )


def _backward_input_projection(
    parameters: ParameterRegistry | ComputeParameterRegistry,
    activation_cache: ActivationCache,
    blocks: BlocksBackwardRecord[TensorView, BlockBackwardRecord[TensorView]],
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> InputProjectionBackwardRecord[TensorView]:
    """Reverse the bias-free input projection from the all-block residual gradient."""

    projection = _backward_projection(
        activation_cache.input_tensor,
        parameters["input_projection.weight"].tensor_view,
        blocks.residual_gradient,
        _finite_phase=_finite_phase,
    )
    return InputProjectionBackwardRecord(
        projection.input_gradient,
        projection.weight_gradient,
    )


def _backward_output_head(
    model: ModelConfiguration,
    parameters: ParameterRegistry | ComputeParameterRegistry,
    activation_cache: ActivationCache,
    output_gradient: TensorView,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> OutputHeadBackwardRecord[TensorView]:
    """Reverse only the configured output projection without publishing graph state."""

    final_normalized = activation_cache.final_normalization.normalized
    output_weight = parameters["output_projection.weight"].tensor_view
    if model.output_bias:
        dense_result = kernels.dense_backward(
            final_normalized,
            output_weight,
            output_gradient,
            _finite_phase=_finite_phase,
        )
        return OutputHeadBackwardRecord(
            dense_result.input_gradient,
            dense_result.weight_gradient,
            dense_result.bias_gradient,
        )
    projection = _backward_projection(
        final_normalized,
        output_weight,
        output_gradient,
        _finite_phase=_finite_phase,
    )
    return OutputHeadBackwardRecord(
        projection.input_gradient,
        projection.weight_gradient,
        None,
    )


def _execute_backward(
    configuration: AdmittedConfiguration,
    parameters: ComputeParameterRegistry,
    cache: ActivationCache,
    target: TensorView,
    finite_phase: NonfinitePhase,
) -> GraphBackwardComputation[TensorView]:
    """Execute the complete private reverse graph under one strict status phase."""

    model = configuration.model_configuration
    selected_loss = _backward_selected_loss(
        configuration.require_workload(loss_required=True),
        cache,
        target,
        _finite_phase=finite_phase,
        device_operations=parameters.device_operations,
    )
    output_head = _backward_output_head(
        model,
        parameters,
        cache,
        selected_loss.output_gradient,
        _finite_phase=finite_phase,
    )
    final_normalization = _backward_final_normalization(
        cache,
        output_head,
        _finite_phase=finite_phase,
    )
    blocks = _backward_blocks(
        parameters,
        cache,
        final_normalization,
        _finite_phase=finite_phase,
    )
    input_projection = _backward_input_projection(
        parameters,
        cache,
        blocks,
        _finite_phase=finite_phase,
    )
    return BackwardComputationRecord(
        selected_loss,
        output_head,
        final_normalization,
        blocks,
        input_projection,
    )
