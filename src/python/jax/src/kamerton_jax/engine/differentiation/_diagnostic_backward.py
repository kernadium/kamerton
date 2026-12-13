"""Inactive same-rule capture staging; no public result or protocol activation."""

from dataclasses import dataclass

from kamerton_jax.configuration import ConfigurationRecord
from kamerton_jax.data_type import TensorView
from kamerton_jax.kernels import KernelError, KernelErrorCode

from .._backward_result import BackwardResult
from .._composed_graph_execution import _cached_graph_arrays
from ..forward import ForwardResult
from ..parameters.parameter_registry import ParameterRegistry
from ._autodiff_capture import compiled_cached_captured_jax_gradient
from ._diagnostic_capture_arrays import DiagnosticCaptureArrays, require_capture_signal_groups
from ._differentiation_boundary import (
    DifferentiationRequest,
    _publish_result,
    _require_finite,
    array_inputs,
    prepare_differentiation,
)
from .autodiff_configuration import require_jax_grad_configuration


@dataclass(frozen=True, slots=True)
class CapturedBackwardInput:
    """Private borrowed graph inputs; stage authenticates them before executing reverse."""

    configuration: ConfigurationRecord
    parameters: ParameterRegistry
    forward_result: ForwardResult
    target: TensorView


@dataclass(frozen=True, slots=True)
class CapturedBackwardCandidate:
    """Complete private values, with graph authority unclaimed until capture authenticates."""

    request: DifferentiationRequest
    backward: BackwardResult
    capture: DiagnosticCaptureArrays


def stage_captured_backward(
    inputs: CapturedBackwardInput,
    groups: tuple[str, ...],
) -> CapturedBackwardCandidate:
    """Run the single cached JAX autodiff driver for diagnostic capture."""
    require_capture_signal_groups(groups)
    require_jax_grad_configuration(inputs.configuration)
    request = prepare_differentiation(
        inputs.configuration, inputs.parameters, inputs.forward_result, inputs.target
    )
    parameter_arrays, _input_array, target_array = array_inputs(request)
    dtype = request.activation_cache.input_tensor.descriptor.element_dtype
    graph = _cached_graph_arrays(request.activation_cache)
    try:
        raw = compiled_cached_captured_jax_gradient(request.model, request.workload, dtype, groups)(
            parameter_arrays, graph, target_array
        )
    except Exception as error:
        raise KernelError(
            KernelErrorCode.KERNEL_EXECUTION_FAILED, f"selected capture reverse failed: {error}"
        ) from error
    _require_finite(raw.finite)
    capture = _require_selected_capture(raw.diagnostic_capture, groups)
    backward = _publish_result(request, raw.loss, raw.parameter_gradients, raw.input_gradient)
    return CapturedBackwardCandidate(request, backward, capture)


def _require_selected_capture(
    capture: DiagnosticCaptureArrays | None, groups: tuple[str, ...]
) -> DiagnosticCaptureArrays:
    """Reject missing selected or extra unselected ports before publishing any private result."""
    if capture is None:
        raise RuntimeError("selected reverse did not produce its complete diagnostic capture")
    reverse = capture.reverse
    for name, value in (
        ("gated_activation_gradients", reverse.gated_activation_gradients),
        ("layer_activation_gradients", reverse.layer_activation_gradients),
        ("output_gradient", reverse.output_gradient),
        ("per_sample_losses", capture.per_sample_losses),
    ):
        if (value is not None) != (name in groups):
            raise RuntimeError(f"selected reverse diagnostic capture differs at {name}")
    return capture
