"""Native composition of one complete python_jax graph and optimizer transaction."""

from dataclasses import dataclass
from typing import final

from kamerton_python_shared.graph.records import TrainingStepFields
from kamerton_python_shared.training.apply_execution import TrainingComposition

from kamerton_jax._internal import jax_backend
from kamerton_jax.configuration import ConfigurationRecord
from kamerton_jax.data_type import TensorView
from kamerton_jax.engine import (
    BackwardResult,
    ForwardResult,
    GradientRegistry,
    ParameterRegistry,
    backward_with_jax_grad,
    forward,
)
from kamerton_jax.engine.program_owner import ProgramOwner
from kamerton_jax.optimizer import OptimizerState
from kamerton_jax.optimizer.errors import OptimizerStateError, OptimizerStateErrorCode
from kamerton_jax.optimizer.freeze import (
    ALL_COHORTS_ACTIVE,
    FreezeSelection,
    authenticate_freeze_selection,
)
from kamerton_jax.optimizer.state import _retained_parameter_views, state_tensor_views

from .optimizer_step import compose_optimizer_step


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingStepRequest:
    """Carry one explicit native transaction without defining a wire payload."""

    configuration: ConfigurationRecord
    parameters: ParameterRegistry
    optimizer_state: OptimizerState
    input_tensor: TensorView
    target: TensorView
    batch_identity: str
    freeze_selection: FreezeSelection = ALL_COHORTS_ACTIVE
    programs: ProgramOwner | None = None


@final
class TrainingStepResult(
    TrainingStepFields[
        TensorView, GradientRegistry, ParameterRegistry, OptimizerState, BackwardResult
    ]
):
    """Retain graph outputs and one matching fresh parameter/state generation.

    The consumed activation cache remains runner-private and is not published.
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
    _gradient_type = GradientRegistry
    _generation_message = "training-step result generations or scope are inconsistent"
    _publication_message = "runner could not publish a complete matching training-step result"
    _publication_errors = (AttributeError, RuntimeError, TypeError, ValueError)
    _publication_refusal = staticmethod(
        lambda message: OptimizerStateError(
            OptimizerStateErrorCode.RESULT_PUBLICATION_FAILED, message
        )
    )
    _read_retained_views = staticmethod(_retained_parameter_views)

    @staticmethod
    def _authenticate_result_storage(
        output: TensorView,
        backward_result: BackwardResult,
        parameters: ParameterRegistry,
        optimizer_state: OptimizerState,
    ) -> None:
        published = (
            output,
            backward_result.loss,
            backward_result.input_gradient,
            *(entry.tensor_view for entry in backward_result.gradient_registry),
            *(entry.tensor_view for entry in parameters),
            *state_tensor_views(optimizer_state),
        )
        for view in published:
            jax_backend.reauthenticate_view(view)
        identities = tuple(view.descriptor.storage_identity for view in published)
        if len(set(identities)) != len(identities):
            raise ValueError("training-step result storage is not fully independent")


def compose_training_step(request: TrainingStepRequest) -> TrainingStepResult:
    """Run forward, cached backward, and cohort-selective apply as one native transaction.

    ``batch_identity`` is a bounded caller label, not a content hash or unique authority. The
    exact retained activation-cache object binds each forward to its one matching backward.
    Caller-owned parameter and optimizer generations remain untouched; only a complete fresh pair
    is returned.
    """

    if type(request) is not TrainingStepRequest:
        raise TypeError("compose_training_step requires an exact native request")
    authenticate_freeze_selection(request.configuration, request.freeze_selection)
    parameters = request.parameters
    return TrainingComposition[
        TrainingStepRequest,
        ForwardResult,
        BackwardResult,
        ParameterRegistry,
        OptimizerState,
        TrainingStepResult,
    ](
        forward=lambda native: forward(
            native.configuration,
            parameters,
            native.input_tensor,
            batch_identity=native.batch_identity,
            programs=native.programs,
        ),
        backward=lambda native, captured: backward_with_jax_grad(
            native.configuration,
            parameters,
            captured,
            native.target,
            programs=native.programs,
        ),
        apply=lambda native, gradients: compose_optimizer_step(
            native.configuration,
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
