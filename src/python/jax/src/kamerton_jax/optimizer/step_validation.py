"""Complete host preflight for one all-active python_jax optimizer transaction."""

from dataclasses import dataclass
from functools import partial
from typing import final

from kamerton_python_shared.optimizer.program.step_admission import (
    GradientSourceReader,
    IdentityAdmissionStage,
    StepAdmissionOperations,
    StepAdmissionPolicy,
    StepIdentityPolicy,
    StepStateTypeSelectors,
    StepStateValidator,
    UpdateCountAdmissionStage,
    authenticate_optimizer_step,
)
from kamerton_python_shared.optimizer.state.custody import StepAdmissionFields

from kamerton_jax.configuration import (
    ConfigurationRecord,
    OptimizerConfiguration,
    OptimizerVariant,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_jax.data_type import ElementDataType

from .errors import (
    OptimizerParameterSourceError,
    OptimizerStateError,
    OptimizerStateErrorCode,
)
from .freeze import (
    ALL_COHORTS_ACTIVE,
    AuthenticatedFreezeSelection,
    FreezeSelection,
    authenticate_freeze_selection,
)
from .inventory import OptimizerStateInventory, build_state_inventory
from .ports import (
    OptimizerGradientSnapshot,
    OptimizerGradientSource,
    OptimizerParameterBinding,
    OptimizerParameterSnapshot,
    OptimizerParameterSource,
)
from .state import (
    Binary32MomentState,
    BlockwiseQ8MomentState,
    OptimizerParameterMomentState,
    OptimizerState,
    OptimizerStateTensor,
    UpdateCohortAgeState,
    _retained_parameter_views,
)
from .state_factory import _parameter_source_reader, _reauthenticate_configuration
from .state_identity import require_compatible_identity, state_identity

_step_validator = StepStateValidator[
    OptimizerParameterBinding,
    OptimizerStateTensor,
    OptimizerState,
].bind(
    StepStateTypeSelectors(
        state=OptimizerState,
        cohort_ages=UpdateCohortAgeState,
        state_tensor=OptimizerStateTensor,
        parameter_moment=OptimizerParameterMomentState,
        binary32_moment=Binary32MomentState,
        blockwise_q8_moment=BlockwiseQ8MomentState,
        parameter_binding=OptimizerParameterBinding,
    ),
    _retained_parameter_views,
    ElementDataType.FP32,
    OptimizerStateError,
    (
        "optimizer moment storage kind differs from its inventory",
        "optimizer q8 moment storage differs from its inventory",
        "optimizer moment tensor count differs from its inventory",
    ),
)
_state_tensor_reader = _step_validator.tensor_reader
_moment_reader = _step_validator.moment_reader
_binding_reader = _step_validator.binding_reader
_gradient_source_reader = GradientSourceReader[ParameterShapePlan, OptimizerGradientSnapshot](
    OptimizerGradientSnapshot,
    (
        AttributeError,
        MemoryError,
        OptimizerParameterSourceError,
        RuntimeError,
        TypeError,
        ValueError,
    ),
    OptimizerStateError,
)


@final
@dataclass(frozen=True, slots=True)
class AuthenticatedOptimizerStep(
    StepAdmissionFields[
        ConfigurationRecord,
        OptimizerConfiguration,
        ParameterShapePlan,
        OptimizerStateInventory,
        OptimizerParameterSnapshot,
        OptimizerGradientSnapshot,
        OptimizerState,
        AuthenticatedFreezeSelection,
    ]
):
    """Hold a complete structural snapshot before any device program executes."""

    configuration_sha256: str


def _validate_state(
    state: OptimizerState,
    inventory: OptimizerStateInventory,
    optimizer: OptimizerConfiguration,
    parameters: OptimizerParameterSnapshot,
    occupied: set[object],
) -> None:
    _step_validator.validate_state(
        state,
        inventory,
        (lambda: OptimizerVariant(optimizer.optimizer_variant), parameters),
        occupied,
        UpdateCountAdmissionStage.BEFORE_STORAGE,
    )


_step_admission_operations = StepAdmissionOperations(
    configuration=_reauthenticate_configuration,
    freeze=authenticate_freeze_selection,
    plan=lambda configuration: plan_parameter_shapes(configuration.model_configuration),
    parameters=_parameter_source_reader.read_source,
    gradients=_gradient_source_reader.read_source,
    bindings=lambda plan, parameters, gradients: set.union(
        *_binding_reader.require_pair(tuple(plan), parameters.bindings, gradients.bindings)
    ),
    gradient_scope=_step_validator.gradient_scope_checker(
        "gradient scope differs from configuration or parameter generation"
    ),
    inventory=lambda configuration, plan, optimizer: build_state_inventory(
        configuration.model_configuration, plan, optimizer.optimizer_variant
    ),
    state=_validate_state,
)
_step_identity_policy = StepIdentityPolicy[ConfigurationRecord, OptimizerState](
    lambda state, configuration: require_compatible_identity(
        state.identity, state_identity(configuration)
    ),
    OptimizerState,
    IdentityAdmissionStage.AFTER_STATE_STRUCTURE,
)


def authenticate_step(
    configuration: ConfigurationRecord,
    parameter_source: OptimizerParameterSource,
    gradient_source: OptimizerGradientSource,
    state: OptimizerState,
    freeze_selection: FreezeSelection = ALL_COHORTS_ACTIVE,
) -> AuthenticatedOptimizerStep:
    """Authenticate every host-visible input before any device program executes."""

    fields, digest = authenticate_optimizer_step(
        configuration,
        (parameter_source, gradient_source),
        (state, freeze_selection),
        _step_admission_operations,
        StepAdmissionPolicy(
            _step_identity_policy,
            partial(OptimizerStateError, OptimizerStateErrorCode.EXTENT_UNREPRESENTABLE),
        ),
    )
    return AuthenticatedOptimizerStep(
        configuration=fields.configuration,
        configuration_sha256=digest,
        optimizer=fields.optimizer,
        plan=fields.plan,
        inventory=fields.inventory,
        parameters=fields.parameters,
        gradients=fields.gradients,
        state=fields.state,
        freeze=fields.freeze,
        cohort_activity=fields.cohort_activity,
    )


__all__ = ["AuthenticatedOptimizerStep", "authenticate_step"]
