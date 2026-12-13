"""Native composition of one complete python_triton graph and optimizer transaction."""

from dataclasses import dataclass
from typing import final

from kamerton_python_shared.graph.records import TrainingStepFields
from kamerton_python_shared.training.apply_execution import TrainingComposition

from kamerton_triton._internal.optimizer_device_adapter import ParameterRegistrySource
from kamerton_triton.configuration import AdmittedConfiguration
from kamerton_triton.data_type import TensorView
from kamerton_triton.engine import (
    BackwardResult,
    ForwardResult,
    GradientRegistry,
    ParameterRegistry,
    backward,
    forward,
)
from kamerton_triton.optimizer import FreezeSelection, OptimizerState, validate_update_state
from kamerton_triton.optimizer.errors import OptimizerStateError, OptimizerStateErrorCode
from kamerton_triton.optimizer.state import _retained_parameter_views

from .optimizer_step import compose_optimizer_step


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingStepRequest:
    """Carry one explicit native transaction without defining a serialized payload."""

    configuration: AdmittedConfiguration
    parameters: ParameterRegistry
    optimizer_state: OptimizerState
    input_tensor: TensorView
    target: TensorView
    batch_identity: str
    freeze_selection: FreezeSelection


@final
class TrainingStepResult(
    TrainingStepFields[
        TensorView, GradientRegistry, ParameterRegistry, OptimizerState, BackwardResult
    ]
):
    """Retain graph outputs and one matching fresh parameter/state generation.

    The forward activation cache is consumed privately by backward and is deliberately not exposed.
    """

    __slots__ = (
        "_gradient_registry",
        "_input_gradient",
        "_loss",
        "_optimizer_state",
        "_output",
        "_parameters",
    )
    _gradient_registry: GradientRegistry
    _input_gradient: TensorView
    _loss: TensorView
    _optimizer_state: OptimizerState
    _output: TensorView
    _parameters: ParameterRegistry

    _construction_message = "TrainingStepResult values are created only by runner composition"

    _view_type = TensorView
    _backward_type = BackwardResult
    _parameter_type = ParameterRegistry
    _state_type = OptimizerState
    _gradient_type = None
    _generation_message = "training-step result generation or parameter owner is invalid"
    _publication_message = "runner could not publish a complete matching training-step result"
    _publication_errors = (AttributeError, TypeError, ValueError)
    _publication_refusal = staticmethod(
        lambda message: OptimizerStateError(
            OptimizerStateErrorCode.RESULT_PUBLICATION_FAILED, message
        )
    )
    _read_retained_views = staticmethod(_retained_parameter_views)

    @staticmethod
    def _authenticate_result_storage(
        _output: TensorView,
        _backward_result: BackwardResult,
        _parameters: ParameterRegistry,
        _optimizer_state: OptimizerState,
    ) -> None:
        # Triton already authenticates physical storage in its producing engine/optimizer routes.
        # The original runner performed no additional native storage operation here.
        return None


def compose_training_step(
    request: TrainingStepRequest,
) -> TrainingStepResult:
    """Compose forward, cached backward, and explicitly selected apply without a wire payload.

    ``batch_identity`` authenticates the actual input-and-target transaction. The caller-owned
    parameter and optimizer generations remain untouched; only a complete fresh pair is returned.
    """

    if type(request) is not TrainingStepRequest:
        raise TypeError("compose_training_step requires an exact native request")
    configuration = request.configuration
    parameters = request.parameters
    validate_update_state(
        configuration,
        ParameterRegistrySource(parameters),
        request.optimizer_state,
        request.freeze_selection,
    )
    return TrainingComposition[
        TrainingStepRequest,
        ForwardResult,
        BackwardResult,
        ParameterRegistry,
        OptimizerState,
        TrainingStepResult,
    ](
        forward=lambda native: forward(
            configuration,
            parameters,
            native.input_tensor,
            batch_identity=native.batch_identity,
        ),
        backward=lambda native, captured: backward(
            configuration, parameters, captured, native.target
        ),
        apply=lambda native, gradients: compose_optimizer_step(
            configuration,
            parameters,
            gradients.gradient_registry,
            native.optimizer_state,
            freeze_selection=native.freeze_selection,
        ),
        publish=lambda captured, gradients, generation, next_parameters, state: (
            TrainingStepResult._create(
                captured.output, gradients, generation, next_parameters, state
            )
        ),
    ).execute(request, parameters)


__all__ = ["TrainingStepRequest", "TrainingStepResult", "compose_training_step"]
