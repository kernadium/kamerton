"""Complete host preflight for one explicitly selected python_triton optimizer transaction."""

from functools import partial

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

from kamerton_triton.configuration import (
    AdmittedConfiguration,
    OptimizerConfiguration,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_triton.data_type import ElementDataType

from .errors import (
    OptimizerParameterSourceError,
    OptimizerStateError,
    OptimizerStateErrorCode,
)
from .freeze import AuthenticatedFreezeSelection, FreezeSelection, authenticate_freeze_selection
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
        "optimizer moment storage kind differs from its variant inventory",
        "optimizer moment storage kind differs from its q8 inventory",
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
        OptimizerParameterSourceError,
        RuntimeError,
        TypeError,
        ValueError,
    ),
    OptimizerStateError,
)


AuthenticatedOptimizerStep = StepAdmissionFields[
    AdmittedConfiguration,
    OptimizerConfiguration,
    ParameterShapePlan,
    OptimizerStateInventory,
    OptimizerParameterSnapshot,
    OptimizerGradientSnapshot,
    OptimizerState,
    AuthenticatedFreezeSelection,
]


def _validate_state(
    state: OptimizerState,
    inventory: OptimizerStateInventory,
    optimizer: OptimizerConfiguration,
    parameters: OptimizerParameterSnapshot,
    occupied: set[object],
) -> None:
    update_count = _validate_persistable_state(state, inventory, optimizer, parameters, occupied)
    _step_validator.require_incrementable(update_count)


def _validate_persistable_state(
    state: OptimizerState,
    inventory: OptimizerStateInventory,
    optimizer: OptimizerConfiguration,
    parameters: OptimizerParameterSnapshot,
    occupied: set[object],
) -> int:
    """Validate complete state while admitting the terminal uint64 receipt value."""

    return _step_validator.validate_state(
        state,
        inventory,
        (lambda: optimizer.optimizer_variant, parameters),
        occupied,
        UpdateCountAdmissionStage.PERSISTED_TERMINAL_ALLOWED,
    )


def validate_update_state(
    configuration: AdmittedConfiguration,
    parameter_source: OptimizerParameterSource,
    state: OptimizerState,
    freeze_selection: FreezeSelection,
) -> None:
    """Validate incoming update authority before a composed graph creates gradients.

    This host-only preflight reads no payload and grants no reusable authorization:
    apply_step still reauthenticates the complete state and actual gradients.
    """

    admitted, optimizer = _reauthenticate_configuration(configuration)
    authenticate_freeze_selection(admitted, freeze_selection)
    if type(state) is OptimizerState:
        require_compatible_identity(state.identity, state_identity(admitted))
    plan = plan_parameter_shapes(admitted.model_configuration)
    parameters = _parameter_source_reader.read_source(parameter_source, plan)
    occupied = _binding_reader.require(tuple(plan), parameters.bindings, "parameter")
    inventory = build_state_inventory(
        admitted.model_configuration, plan, optimizer.optimizer_variant
    )
    _validate_state(state, inventory, optimizer, parameters, occupied)


_step_admission_operations = StepAdmissionOperations(
    configuration=lambda configuration: (
        *_reauthenticate_configuration(configuration),
        configuration.configuration_sha256,
    ),
    freeze=authenticate_freeze_selection,
    plan=lambda configuration: plan_parameter_shapes(configuration.model_configuration),
    parameters=_parameter_source_reader.read_source,
    gradients=_gradient_source_reader.read_source,
    bindings=lambda plan, parameters, gradients: set.union(
        *_binding_reader.require_pair(tuple(plan), parameters.bindings, gradients.bindings)
    ),
    gradient_scope=_step_validator.gradient_scope_checker(
        "gradient scope differs from the admitted configuration and parameter generation"
    ),
    inventory=lambda configuration, plan, optimizer: build_state_inventory(
        configuration.model_configuration, plan, optimizer.optimizer_variant
    ),
    state=_validate_state,
)
_step_identity_policy = StepIdentityPolicy[AdmittedConfiguration, OptimizerState](
    lambda state, configuration: require_compatible_identity(
        state.identity, state_identity(configuration)
    ),
    OptimizerState,
    IdentityAdmissionStage.EARLY_TYPED_STATE,
)


def authenticate_step(
    configuration: AdmittedConfiguration,
    parameter_source: OptimizerParameterSource,
    gradient_source: OptimizerGradientSource,
    state: OptimizerState,
    freeze_selection: FreezeSelection,
) -> AuthenticatedOptimizerStep:
    """Authenticate every host-visible input before allocating a device candidate."""

    fields, _digest = authenticate_optimizer_step(
        configuration,
        (parameter_source, gradient_source),
        (state, freeze_selection),
        _step_admission_operations,
        StepAdmissionPolicy(
            _step_identity_policy,
            partial(OptimizerStateError, OptimizerStateErrorCode.EXTENT_UNREPRESENTABLE),
        ),
    )
    return fields


__all__ = ["AuthenticatedOptimizerStep", "authenticate_step", "validate_update_state"]
