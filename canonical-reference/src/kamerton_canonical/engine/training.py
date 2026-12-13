"""GRAPH-001 losses and reverse orchestration under bound NUMERICS-001 stores."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import final

import numpy as np

from ..configuration import ModelConfiguration, WorkloadConfiguration
from ..configuration.workload import _revalidate_workload_configuration
from ..data_type import (
    FloatTensor,
    NumericMode,
    ParameterMap,
    Target,
    require_finite,
    require_numeric_mode,
    require_tensor,
)
from ..errors import CanonicalReferenceError
from ..kernels.graph_elementary import rms_norm_backward
from ..kernels.graph_losses import loss_gradient
from ..kernels.operators import (
    AddTraceRoute,
    LinearTraceRoute,
    NumericContext,
    NumericTrace,
    NumericTraceRecorder,
    add_activations,
    dense_backward,
    matrix_backward,
)
from ..kernels.swiglu import SwiGLUTraceRoute, swiglu_backward
from .activation_cache import (
    ActivationRecord,
    BlockActivationRecord,
    consume_activation_record,
    require_configuration_sha256,
    validate_activation_record,
    validate_lifecycle_authority,
)
from .inference import ForwardResult
from .registry import (
    GradientRegistry,
    block_prefix,
    parameter_fingerprint,
    parameter_generation_id,
    parameter_specs,
    validate_parameters,
)


@final
@dataclass(frozen=True, slots=True)
class BackwardResult:
    """Carry loss and gradients with their bound mode and optional raw numeric trace."""

    loss: np.float32
    input_gradient: FloatTensor
    gradient_registry: GradientRegistry
    numeric_mode: NumericMode
    capture_numeric_trace: bool
    numeric_trace: NumericTrace | None


@final
@dataclass(frozen=True, slots=True)
class BackwardRequest:
    """Bind a backward target to the complete configuration that produced its cache."""

    target: Target
    configuration_sha256: str

    def __post_init__(self) -> None:
        require_configuration_sha256(self.configuration_sha256)


@final
@dataclass(frozen=True, slots=True)
class _PreparedBackward:
    workload: WorkloadConfiguration
    activation_record: ActivationRecord
    context: NumericContext
    target: Target
    parameters: Mapping[str, FloatTensor]


def _block_backward(
    parameters: Mapping[str, FloatTensor],
    block_record: BlockActivationRecord,
    residual_gradient: FloatTensor,
    context: NumericContext,
    residual_gradient_source_site: str,
) -> tuple[FloatTensor, ParameterMap]:
    prefix = block_prefix(block_record.block_number)
    gated_gradient, down_weight_gradient = matrix_backward(
        block_record.gated_activation,
        parameters[f"{prefix}.down_projection.weight"],
        residual_gradient,
        context,
        LinearTraceRoute(f"{prefix}.down_projection", residual_gradient_source_site),
    )
    swiglu_result = swiglu_backward(
        block_record.up_projection,
        block_record.gate_projection,
        gated_gradient,
        context,
        SwiGLUTraceRoute(prefix, f"{prefix}.down_projection.input_gradient"),
    )
    up_gradient = swiglu_result.up_projection_gradient
    gate_gradient = swiglu_result.gate_gradient
    up_input_gradient, up_weight_gradient = matrix_backward(
        block_record.normalized,
        parameters[f"{prefix}.up_projection.weight"],
        up_gradient,
        context,
        LinearTraceRoute(f"{prefix}.up_projection", f"{prefix}.up_gradient"),
    )
    gate_input_gradient, gate_weight_gradient = matrix_backward(
        block_record.normalized,
        parameters[f"{prefix}.gate_projection.weight"],
        gate_gradient,
        context,
        LinearTraceRoute(f"{prefix}.gate_projection", f"{prefix}.gate_gradient"),
    )
    normalized_gradient = add_activations(
        up_input_gradient,
        gate_input_gradient,
        context,
        AddTraceRoute(
            f"{prefix}.normalized_gradient",
            "activation_gradient_add",
            (
                f"{prefix}.up_projection.input_gradient",
                f"{prefix}.gate_projection.input_gradient",
            ),
        ),
    )
    normalization_input_gradient, scale_gradient = rms_norm_backward(
        normalized_gradient,
        block_record.normalization,
        context,
        f"{prefix}.normalization",
        normalized_gradient_source_site=f"{prefix}.normalized_gradient",
    )
    next_residual_gradient = add_activations(
        residual_gradient,
        normalization_input_gradient,
        context,
        AddTraceRoute(
            f"{prefix}.residual_gradient",
            "activation_gradient_add",
            (
                residual_gradient_source_site,
                f"{prefix}.normalization.input_gradient",
            ),
        ),
    )
    return next_residual_gradient, {
        f"{prefix}.normalization_scale": scale_gradient,
        f"{prefix}.up_projection.weight": up_weight_gradient,
        f"{prefix}.gate_projection.weight": gate_weight_gradient,
        f"{prefix}.down_projection.weight": down_weight_gradient,
    }


def _output_backward(
    configuration: ModelConfiguration,
    parameters: Mapping[str, FloatTensor],
    activation_record: ActivationRecord,
    output_gradient: FloatTensor,
    context: NumericContext,
) -> tuple[FloatTensor, ParameterMap]:
    if configuration.output_bias:
        result = dense_backward(
            activation_record.final_normalized,
            parameters["output_projection.weight"],
            output_gradient,
            context,
            LinearTraceRoute("output_projection", "output_gradient"),
        )
        return result.input_gradient, {
            "output_projection.weight": result.weight_gradient,
            "output_projection.bias": result.bias_gradient,
        }
    input_gradient, weight_gradient = matrix_backward(
        activation_record.final_normalized,
        parameters["output_projection.weight"],
        output_gradient,
        context,
        LinearTraceRoute("output_projection", "output_gradient"),
    )
    return input_gradient, {"output_projection.weight": weight_gradient}


def _backward_numeric_context(forward_result: ForwardResult) -> NumericContext:
    activation_record = forward_result.activation_record
    validate_lifecycle_authority(activation_record, forward_result._lifecycle_authority)
    checked_mode = require_numeric_mode(forward_result.numeric_mode)
    if activation_record.numeric_mode != checked_mode:
        raise CanonicalReferenceError(
            "forward result and activation record use different numeric modes"
        )
    capture = forward_result.capture_numeric_trace
    if not isinstance(capture, bool) or not isinstance(
        activation_record.capture_numeric_trace, bool
    ):
        raise CanonicalReferenceError("forward result trace capture binding must be boolean")
    if activation_record.capture_numeric_trace != capture:
        raise CanonicalReferenceError(
            "forward result and activation record disagree on trace capture"
        )
    if (forward_result.numeric_trace is not None) != capture:
        raise CanonicalReferenceError("forward result does not carry the requested numeric trace")
    return NumericContext(
        checked_mode,
        NumericTraceRecorder() if capture else None,
        forward_result._lifecycle_authority.tolerance_profile,
    )


def _validate_target(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    target: Target,
) -> None:
    if workload_configuration.loss_identity == "mean_squared_error":
        checked = require_tensor(
            target,
            np.float32,
            (workload_configuration.batch_size, configuration.output_width),
            "mean_squared_error target",
        )
        require_finite(checked, "target")
        return
    if workload_configuration.loss_identity != "softmax_cross_entropy":
        raise CanonicalReferenceError("backward requires a nonnull workload loss_identity")
    checked_class_index = require_tensor(
        target,
        np.uint32,
        (workload_configuration.batch_size,),
        "softmax_cross_entropy target",
    )
    if bool(np.any(checked_class_index >= configuration.output_width)):
        raise CanonicalReferenceError("softmax_cross_entropy class_index is out of range")


def _prepare_backward(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    parameters: Mapping[str, FloatTensor],
    forward_result: ForwardResult,
    request: BackwardRequest,
) -> _PreparedBackward:
    if type(request) is not BackwardRequest:
        raise CanonicalReferenceError("request must be an exact BackwardRequest")
    if type(forward_result) is not ForwardResult:
        raise CanonicalReferenceError("forward_result must be an exact ForwardResult")
    checked_workload = _revalidate_workload_configuration(workload_configuration)
    activation_record = forward_result.activation_record
    validate_activation_record(configuration, checked_workload, activation_record)
    if activation_record.configuration_sha256 != require_configuration_sha256(
        request.configuration_sha256
    ):
        raise CanonicalReferenceError(
            "forward cache was produced under a different complete configuration"
        )
    context = _backward_numeric_context(forward_result)
    target = request.target
    validated = validate_parameters(configuration, parameters)
    activation_record._lifecycle_authority.authenticate_parameter_fingerprint(
        parameter_fingerprint(validated)
    )
    if activation_record.parameter_generation_id != parameter_generation_id(parameters):
        raise CanonicalReferenceError(
            "forward cache was produced from a different parameter generation"
        )
    _validate_target(configuration, checked_workload, target)
    consume_activation_record(activation_record, forward_result._lifecycle_authority)
    return _PreparedBackward(
        checked_workload,
        activation_record,
        context,
        target,
        validated,
    )


def backward(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    parameters: Mapping[str, FloatTensor],
    forward_result: ForwardResult,
    request: BackwardRequest,
) -> BackwardResult:
    """Return GRAPH-001 gradients or refuse an invalid runtime, registry, cache, or target."""
    prepared = _prepare_backward(
        configuration,
        workload_configuration,
        parameters,
        forward_result,
        request,
    )
    activation_record = prepared.activation_record
    context = prepared.context
    validated = prepared.parameters
    loss, output_gradient = loss_gradient(
        configuration,
        prepared.workload,
        activation_record.output,
        prepared.target,
        context,
    )
    output_input_gradient, gradients_by_name = _output_backward(
        configuration, validated, activation_record, output_gradient, context
    )
    residual_gradient, final_scale_gradient = rms_norm_backward(
        output_input_gradient,
        activation_record.final_normalization,
        context,
        "final_normalization",
        normalized_gradient_source_site="output_projection.input_gradient",
    )
    gradients_by_name["final_normalization.normalization_scale"] = final_scale_gradient
    residual_gradient_source_site = "final_normalization.input_gradient"
    for block_record in reversed(activation_record.blocks):
        residual_gradient, block_gradients = _block_backward(
            validated,
            block_record,
            residual_gradient,
            context,
            residual_gradient_source_site,
        )
        gradients_by_name.update(block_gradients)
        residual_gradient_source_site = (
            f"{block_prefix(block_record.block_number)}.residual_gradient"
        )
    input_gradient, input_weight_gradient = matrix_backward(
        activation_record.input_tensor,
        validated["input_projection.weight"],
        residual_gradient,
        context,
        LinearTraceRoute("input_projection", residual_gradient_source_site),
    )
    gradients_by_name["input_projection.weight"] = input_weight_gradient
    ordered_gradients = {
        spec.name: gradients_by_name[spec.name] for spec in parameter_specs(configuration)
    }
    for name, gradient in ordered_gradients.items():
        require_finite(gradient, f"gradient {name}")
    require_finite(input_gradient, "input gradient")
    return BackwardResult(
        loss,
        input_gradient,
        GradientRegistry(
            entries=ordered_gradients,
            source_parameter_generation_id=activation_record.parameter_generation_id,
        ),
        context.numeric_mode,
        forward_result.capture_numeric_trace,
        context.recorder.freeze() if context.recorder is not None else None,
    )
