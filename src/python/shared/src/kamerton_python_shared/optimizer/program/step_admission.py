"""Ordered optimizer host admission; native mechanisms bind validation and refusal policy."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from functools import partial
from typing import Protocol, assert_never, cast

from kamerton_canonical.optimizer.cohorts import FreezeSelection
from kamerton_python_shared.configuration.metadata import ParameterDescriptor, ParameterShape
from kamerton_python_shared.data_type.storage import SourceSnapshotFailure
from kamerton_python_shared.optimizer.program.custody import ParameterSnapshotPort
from kamerton_python_shared.optimizer.state._custody_protocols import (
    _Binary32Moment,
    _BlockwiseMoment,
    _CodedErrorType,
    _HeaderParameters,
    _ParameterMomentInventory,
    _SourceBinding,
    _StateTensor,
)
from kamerton_python_shared.optimizer.state.custody import (
    ParameterBindingReader,
    ParameterBindingRefusals,
    StateHeaderReader,
    StateTensorReader,
    StepAdmissionFields,
    cohort_activity,
    parameter_binding_reader,
    require_incrementable_update_count,
    require_parameter_moment_inventory,
)
from kamerton_python_shared.optimizer.state.error_codes import OptimizerStateErrorCode
from kamerton_python_shared.optimizer.state.persisted_values import (
    MomentStorageReader,
    _MomentSpecification,
    _TensorSpecification,
)
from kamerton_python_shared.optimizer.state.registry_capture import (
    _GradientLineage,
    capture_exact_source_snapshot,
    require_gradient_scope,
)
from kamerton_python_shared.optimizer.state.variant import OptimizerVariant


class _FrozenCohorts(Protocol):
    @property
    def frozen_cohorts(self) -> frozenset[int]: ...


class _CohortSpec(Protocol):
    @property
    def shape(self) -> ParameterShape: ...


class _StepInventory(Protocol):
    @property
    def first_beta_product(self) -> _CohortSpec: ...


class IdentityAdmissionStage(Enum):
    EARLY_TYPED_STATE = "early_typed_state"
    AFTER_STATE_STRUCTURE = "after_state_structure"


class UpdateCountAdmissionStage(Enum):
    BEFORE_STORAGE = "before_storage"
    AFTER_STORAGE = "after_storage"
    PERSISTED_TERMINAL_ALLOWED = "persisted_terminal_allowed"


@dataclass(frozen=True, slots=True)
class StepIdentityPolicy[Configuration, State]:
    """Triton rejects a typed stale state before source reads; JAX admits state structure first."""

    require: Callable[[State, Configuration], None]
    state_type: type[State]
    stage: IdentityAdmissionStage


@dataclass(frozen=True, slots=True)
class StepAdmissionPolicy[Configuration, State]:
    identity: StepIdentityPolicy[Configuration, State]
    activity_allocation_refusal: Callable[[str], Exception]


@dataclass(frozen=True, slots=True)
class UpdateCountAdmission:
    stage: UpdateCountAdmissionStage
    require_incrementable: Callable[[int], None]


@dataclass(frozen=True, slots=True, kw_only=True)
class StepAdmissionOperations[
    Configuration,
    Optimizer,
    Plan,
    Inventory,
    Parameters,
    Gradients,
    State,
    Freeze,
    ParameterSource,
    GradientSource,
]:
    configuration: Callable[[Configuration], tuple[Configuration, Optimizer, str]]
    freeze: Callable[[Configuration, FreezeSelection], Freeze]
    plan: Callable[[Configuration], Plan]
    parameters: Callable[[ParameterSource, Plan], Parameters]
    gradients: Callable[[GradientSource, Plan], Gradients]
    bindings: Callable[[Plan, Parameters, Gradients], set[object]]
    gradient_scope: Callable[[Configuration, str, Parameters, Gradients], None]
    inventory: Callable[[Configuration, Plan, Optimizer], Inventory]
    state: Callable[[State, Inventory, Optimizer, Parameters, set[object]], None]


def authenticate_optimizer_step[
    Configuration,
    Optimizer,
    Plan,
    Inventory: _StepInventory,
    Parameters,
    Gradients,
    State,
    Freeze: _FrozenCohorts,
    ParameterSource,
    GradientSource,
](
    configuration: Configuration,
    sources: tuple[ParameterSource, GradientSource],
    state_and_freeze: tuple[State, FreezeSelection],
    operations: StepAdmissionOperations[
        Configuration,
        Optimizer,
        Plan,
        Inventory,
        Parameters,
        Gradients,
        State,
        Freeze,
        ParameterSource,
        GradientSource,
    ],
    policy: StepAdmissionPolicy[Configuration, State],
) -> tuple[
    StepAdmissionFields[
        Configuration, Optimizer, Plan, Inventory, Parameters, Gradients, State, Freeze
    ],
    str,
]:
    """The sole staged transaction; no port call crosses its native-selected stage order."""

    state, freeze_selection = state_and_freeze
    identity = policy.identity
    admitted, optimizer, digest = operations.configuration(configuration)
    freeze = operations.freeze(admitted, freeze_selection)
    _require_early_identity(state, admitted, identity)
    plan = operations.plan(admitted)
    parameters = operations.parameters(sources[0], plan)
    gradients = operations.gradients(sources[1], plan)
    occupied = operations.bindings(plan, parameters, gradients)
    operations.gradient_scope(admitted, digest, parameters, gradients)
    inventory = operations.inventory(admitted, plan, optimizer)
    operations.state(state, inventory, optimizer, parameters, occupied)
    if identity.stage is IdentityAdmissionStage.AFTER_STATE_STRUCTURE:
        identity.require(state, admitted)
    try:
        activity = cohort_activity(
            inventory.first_beta_product.shape.checked_element_count, freeze.frozen_cohorts
        )
    except MemoryError as error:
        raise policy.activity_allocation_refusal(
            "optimizer cohort activity cannot be materialized"
        ) from error
    return StepAdmissionFields(
        configuration=admitted,
        optimizer=optimizer,
        plan=plan,
        inventory=inventory,
        parameters=parameters,
        gradients=gradients,
        state=state,
        freeze=freeze,
        cohort_activity=activity,
    ), digest


def _require_early_identity[Configuration, State](
    state: State,
    configuration: Configuration,
    identity: StepIdentityPolicy[Configuration, State],
) -> None:
    """Validate the named early stage without moving it across native source/state reads."""

    match identity.stage:
        case IdentityAdmissionStage.EARLY_TYPED_STATE:
            if type(state) is identity.state_type:
                identity.require(state, configuration)
        case IdentityAdmissionStage.AFTER_STATE_STRUCTURE:
            pass
        case _ as unknown:
            assert_never(unknown)


def require_complete_optimizer_state(
    read_header: Callable[[], int],
    require_moments: Callable[[], None],
    require_products: tuple[Callable[[], None], Callable[[], None]],
    overflow: UpdateCountAdmission,
) -> int:
    """One structural sequence, retaining JAX's early and Triton's late overflow stage.

    Persistence omits incrementability while retaining the exact complete-state checks.
    """

    count = read_header()
    stage = overflow.stage
    require_incrementable = overflow.require_incrementable
    match stage:
        case UpdateCountAdmissionStage.BEFORE_STORAGE:
            require_incrementable(count)
        case (
            UpdateCountAdmissionStage.AFTER_STORAGE
            | UpdateCountAdmissionStage.PERSISTED_TERMINAL_ALLOWED
        ):
            pass
        case _ as unknown:
            assert_never(unknown)
    require_moments()
    for require_product in require_products:
        require_product()
    if stage is UpdateCountAdmissionStage.AFTER_STORAGE:
        require_incrementable(count)
    return count


class _CohortProducts(Protocol):
    @property
    def first_beta_product(self) -> _StateTensor: ...
    @property
    def second_beta_product(self) -> _StateTensor: ...


class _ValidatedState(Protocol):
    @property
    def parameter_states(self) -> tuple[_ParameterMomentInventory[object], ...]: ...
    @property
    def cohort_ages(self) -> _CohortProducts: ...


class _ValidatedInventory(Protocol):
    @property
    def parameter_moments(self) -> tuple[_ParameterMomentInventory[_MomentSpecification], ...]: ...
    @property
    def first_beta_product(self) -> _TensorSpecification: ...
    @property
    def second_beta_product(self) -> _TensorSpecification: ...


@dataclass(frozen=True, slots=True)
class GradientSourceReader[Plan, Gradients]:
    """Authenticate one exact gradient snapshot inside the engine's source-error boundary."""

    snapshot_type: type[Gradients]
    source_errors: tuple[type[Exception], ...]
    build_error: Callable[[OptimizerStateErrorCode, str], Exception]

    def read_source(self, source: ParameterSnapshotPort[Plan, Gradients], plan: Plan) -> Gradients:
        return capture_exact_source_snapshot(
            snapshot_type=self.snapshot_type,
            foreign_message="optimizer gradient source returned a foreign snapshot",
            read_source=lambda: source.snapshot(plan),
            failure=SourceSnapshotFailure(
                self.source_errors,
                partial(self.build_error, OptimizerStateErrorCode.GRADIENT_SCOPE_MISMATCH),
                "optim.apply_step could not authenticate the gradient source",
            ),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class StepStateTypeSelectors[
    Binding: _SourceBinding[ParameterDescriptor],
    Tensor: _StateTensor,
    State: _ValidatedState,
]:
    """Name the runtime state classes bound into a StepStateValidator."""

    state: type[State]
    cohort_ages: type[object]
    state_tensor: type[Tensor]
    parameter_moment: type[object]
    binary32_moment: type[_Binary32Moment[Tensor]]
    blockwise_q8_moment: type[_BlockwiseMoment[Tensor]]
    parameter_binding: type[Binding]


@dataclass(frozen=True, slots=True, kw_only=True)
class StepStateValidator[
    Binding: _SourceBinding[ParameterDescriptor],
    Tensor: _StateTensor,
    State: _ValidatedState,
]:
    """Bundle engine-owned step-validation readers without altering stage or message policy."""

    header_reader: StateHeaderReader[State]
    tensor_reader: StateTensorReader[Tensor]
    moment_reader: MomentStorageReader[Tensor]
    binding_reader: ParameterBindingReader[ParameterDescriptor, Binding, object]
    parameter_moment_type: type[object]
    build_error: Callable[[OptimizerStateErrorCode, str], Exception]

    @classmethod
    def bind(
        cls,
        selectors: StepStateTypeSelectors[Binding, Tensor, State],
        retained_views: Callable[[State], tuple[object, ...]],
        fp32_dtype: object,
        error_type: type[Exception],
        moment_messages: tuple[str, str, str],
    ) -> StepStateValidator[Binding, Tensor, State]:
        build_error = cast(_CodedErrorType, error_type)
        mismatch = partial(build_error, OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH)
        plan_mismatch = partial(build_error, OptimizerStateErrorCode.PARAMETER_PLAN_MISMATCH)
        tensor_reader = StateTensorReader(selectors.state_tensor, error_type, mismatch)
        return cls(
            header_reader=StateHeaderReader(
                (selectors.state, selectors.cohort_ages), retained_views, mismatch
            ),
            tensor_reader=tensor_reader,
            moment_reader=MomentStorageReader(
                (selectors.binary32_moment, selectors.blockwise_q8_moment),
                mismatch,
                moment_messages,
                tensor_reader.require,
            ),
            binding_reader=parameter_binding_reader(
                selectors.parameter_binding,
                fp32_dtype,
                ParameterBindingRefusals(error_type, plan_mismatch),
            ),
            parameter_moment_type=selectors.parameter_moment,
            build_error=build_error,
        )

    def require_incrementable(self, update_count: int) -> None:
        require_incrementable_update_count(
            update_count, partial(self.build_error, OptimizerStateErrorCode.UPDATE_COUNT_OVERFLOW)
        )

    def gradient_scope_checker(
        self, message: str
    ) -> Callable[[object, str, _HeaderParameters, _GradientLineage], None]:
        def check(
            _configuration: object,
            digest: str,
            parameters: _HeaderParameters,
            gradients: _GradientLineage,
        ) -> None:
            require_gradient_scope(
                gradients,
                lambda: digest,
                lambda: parameters.parameter_generation_id,
                lambda: self.build_error(OptimizerStateErrorCode.GRADIENT_SCOPE_MISMATCH, message),
            )

        return check

    def _require_beta_product(
        self, actual: _StateTensor, spec: _TensorSpecification, occupied: set[object]
    ) -> None:
        self.tensor_reader.require_named(
            cast(Tensor, actual),
            canonical_name=spec.canonical_name,
            shape=spec.shape.dimensions,
            element_dtype=spec.element_dtype,
            occupied=occupied,
        )

    def validate_state(
        self,
        state: State,
        inventory: _ValidatedInventory,
        variant_and_parameters: tuple[Callable[[], OptimizerVariant], _HeaderParameters],
        occupied: set[object],
        stage: UpdateCountAdmissionStage,
    ) -> int:
        read_variant, parameters = variant_and_parameters
        return require_complete_optimizer_state(
            lambda: self.header_reader.require(
                state, parameters, (read_variant, lambda: len(inventory.parameter_moments))
            ),
            lambda: require_parameter_moment_inventory(
                state.parameter_states,
                inventory.parameter_moments,
                self.parameter_moment_type,
                partial(self.moment_reader.require, occupied=occupied),
                partial(self.build_error, OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH),
            ),
            (
                lambda: self._require_beta_product(
                    state.cohort_ages.first_beta_product, inventory.first_beta_product, occupied
                ),
                lambda: self._require_beta_product(
                    state.cohort_ages.second_beta_product, inventory.second_beta_product, occupied
                ),
            ),
            UpdateCountAdmission(stage, self.require_incrementable),
        )
