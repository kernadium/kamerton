"""Project admitted optimizer operands into native requests, without arithmetic or execution."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, TypedDict, TypeGuard, Unpack, cast

from kamerton_python_shared.configuration.metadata import OptimizerScalars
from kamerton_python_shared.optimizer.state._custody_protocols import (
    _BetaProductPair,
    _IdentifiedView,
    _IdentifiedViewOwner,
)
from kamerton_python_shared.optimizer.state.custody import (
    CohortActivity,
    OptimizerStateTypes,
    _IdentifiedBinding,
    _IdentifiedCohortAges,
    _MomentPair,
    _OccupiedMoment,
    occupied_optimizer_storage,
)
from kamerton_python_shared.optimizer.state.error_codes import OptimizerStateErrorCode
from kamerton_python_shared.optimizer.state.values import optimizer_apply_generation


class _ProgramBinding[View, Shape](Protocol):
    @property
    def tensor_view(self) -> View: ...

    @property
    def descriptor(self) -> _ProgramDescriptor[Shape]: ...


class _ProgramDescriptor[Shape](Protocol):
    @property
    def shape(self) -> Shape: ...


class _ProgramTensor[View, Shape](Protocol):
    @property
    def tensor_view(self) -> View: ...

    @property
    def shape(self) -> Shape: ...


class _Binary32ProgramMoment[View, Shape](Protocol):
    @property
    def values(self) -> _ProgramTensor[View, Shape]: ...


class _Q8ProgramMoment[View, Shape](Protocol):
    @property
    def moment_code(self) -> _ProgramTensor[View, Shape]: ...

    @property
    def moment_scale(self) -> _ProgramTensor[View, Shape]: ...


class Binary32ProgramInputs[View, Shape, Scalars](TypedDict):
    parameter: View
    gradient: View
    first_moment: View
    second_moment: View
    first_beta_product: View
    second_beta_product: View
    shape: Shape
    scalars: Scalars
    cohort_activity: CohortActivity


class Q8ProgramInputs[View, Shape, Scalars](TypedDict):
    parameter: View
    gradient: View
    first_moment_code: View
    first_moment_scale: View
    second_moment_code: View
    second_moment_scale: View
    first_beta_product: View
    second_beta_product: View
    shape: Shape
    scale_shape: Shape
    scalars: Scalars
    cohort_activity: CohortActivity


def binary32_program_inputs[View, Shape, Scalars](
    bindings: tuple[_ProgramBinding[View, Shape], _ProgramBinding[View, Shape]],
    moments: tuple[_Binary32ProgramMoment[View, Shape], _Binary32ProgramMoment[View, Shape]],
    products: tuple[View, View],
    readers: tuple[Callable[[], Scalars], Callable[[], CohortActivity]],
    *,
    activity_first: bool,
) -> Binary32ProgramInputs[View, Shape, Scalars]:
    """Project admitted resident operands; native callers retain representation guards."""

    parameter, gradient = bindings
    read_scalars, read_activity = readers
    activity = read_activity() if activity_first else None
    first, second = moments
    return Binary32ProgramInputs(
        parameter=parameter.tensor_view,
        gradient=gradient.tensor_view,
        first_moment=first.values.tensor_view,
        second_moment=second.values.tensor_view,
        first_beta_product=products[0],
        second_beta_product=products[1],
        shape=parameter.descriptor.shape,
        scalars=read_scalars(),
        cohort_activity=activity if activity is not None else read_activity(),
    )


def q8_program_inputs[View, Shape, Scalars](
    bindings: tuple[_ProgramBinding[View, Shape], _ProgramBinding[View, Shape]],
    moments: tuple[_Q8ProgramMoment[View, Shape], _Q8ProgramMoment[View, Shape]],
    products: tuple[View, View],
    readers: tuple[Callable[[], Scalars], Callable[[], CohortActivity]],
    *,
    activity_first: bool,
) -> Q8ProgramInputs[View, Shape, Scalars]:
    """Project the original Q8 operand order, including each native scale-shape read."""

    parameter, gradient = bindings
    read_scalars, read_activity = readers
    activity = read_activity() if activity_first else None
    first, second = moments
    return Q8ProgramInputs(
        parameter=parameter.tensor_view,
        gradient=gradient.tensor_view,
        first_moment_code=first.moment_code.tensor_view,
        first_moment_scale=first.moment_scale.tensor_view,
        second_moment_code=second.moment_code.tensor_view,
        second_moment_scale=second.moment_scale.tensor_view,
        first_beta_product=products[0],
        second_beta_product=products[1],
        shape=parameter.descriptor.shape,
        scale_shape=first.moment_scale.shape,
        scalars=read_scalars(),
        cohort_activity=activity if activity is not None else read_activity(),
    )


class AdvanceCohortProgramInputs[View](TypedDict):
    first_beta_product: View
    second_beta_product: View
    beta_one: float
    beta_two: float
    cohort_activity: CohortActivity


class _AdvanceCohortRequestConstructor[View, CohortRequest](Protocol):
    def __call__(self, **inputs: Unpack[AdvanceCohortProgramInputs[View]]) -> CohortRequest: ...


class _Binary32RequestConstructor[View, Shape, Scalars, Request](Protocol):
    def __call__(
        self, **inputs: Unpack[Binary32ProgramInputs[View, Shape, Scalars]]
    ) -> Request: ...


class _Q8RequestConstructor[View, Shape, Scalars, Request](Protocol):
    def __call__(self, **inputs: Unpack[Q8ProgramInputs[View, Shape, Scalars]]) -> Request: ...


class _StepBindings[Identity](Protocol):
    @property
    def bindings(self) -> tuple[_IdentifiedBinding[Identity], ...]: ...


class _StepOptimizerState[Identity](Protocol):
    @property
    def parameter_states(self) -> tuple[_MomentPair[_OccupiedMoment[Identity]], ...]: ...

    @property
    def cohort_ages(self) -> _IdentifiedCohortAges[Identity]: ...


class _AuthenticatedStepSource[Identity](Protocol):
    @property
    def parameters(self) -> _StepBindings[Identity]: ...

    @property
    def gradients(self) -> _StepBindings[Identity]: ...

    @property
    def state(self) -> _StepOptimizerState[Identity]: ...

    @property
    def optimizer(self) -> OptimizerScalars: ...

    @property
    def cohort_activity(self) -> CohortActivity: ...


class _StepStatePolicy(Protocol):
    @property
    def binary32_moment(self) -> object: ...

    @property
    def blockwise_moment(self) -> object: ...

    @property
    def build_error(self) -> Callable[[OptimizerStateErrorCode, str], Exception]: ...


type _StepProgramMoment[View, Shape] = (
    _Binary32ProgramMoment[View, Shape] | _Q8ProgramMoment[View, Shape]
)


@dataclass(frozen=True, slots=True, kw_only=True)
class ParameterProgramOperands[View, Shape, Scalars]:
    """Named admitted operands for one parameter step request."""

    parameter: _ProgramBinding[View, Shape]
    gradient: _ProgramBinding[View, Shape]
    first_moment: _StepProgramMoment[View, Shape]
    second_moment: _StepProgramMoment[View, Shape]
    first_beta_product: View
    second_beta_product: View
    read_scalars: Callable[[], Scalars]
    read_activity: Callable[[], CohortActivity]


class StepScalarTiming(Enum):
    """Evaluation order of scalar projection relative to moment-kind dispatch."""

    BEFORE_MOMENT_DISPATCH = "before_moment_dispatch"
    AFTER_MOMENT_DISPATCH = "after_moment_dispatch"


class ApplyGenerationOrder(Enum):
    """Engine-owned digest framing order between update count and freeze authority."""

    UPDATE_COUNT_FIRST = "update_count_first"
    FREEZE_FIRST = "freeze_first"


class _ModelConfigurationOwner[Model](Protocol):
    @property
    def model_configuration(self) -> Model: ...


class _DescribedBinding[View, Descriptor](Protocol):
    @property
    def tensor_view(self) -> View: ...

    @property
    def descriptor(self) -> Descriptor: ...


class _IndexedBindings[View, Descriptor](Protocol):
    @property
    def bindings(self) -> tuple[_DescribedBinding[View, Descriptor], ...]: ...


class _IndexedStepState[View, Shape](Protocol):
    @property
    def parameter_states(self) -> tuple[_MomentPair[_StepProgramMoment[View, Shape]], ...]: ...


class _IndexedStepSource[View, Shape, Model, Descriptor, Optimizer](Protocol):
    @property
    def configuration(self) -> _ModelConfigurationOwner[Model]: ...

    @property
    def optimizer(self) -> Optimizer: ...

    @property
    def parameters(self) -> _IndexedBindings[View, Descriptor]: ...

    @property
    def gradients(self) -> _IndexedBindings[View, Descriptor]: ...

    @property
    def state(self) -> _IndexedStepState[View, Shape]: ...

    @property
    def cohort_activity(self) -> CohortActivity: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class StepProgramSpec[View, Shape, Scalars, CohortRequest, ParameterRequest]:
    """Typed native step request constructors, moment guards and refusal messages."""

    state_types: _StepStatePolicy
    step_request_type: type[object]
    advance_cohort_request_type: _AdvanceCohortRequestConstructor[View, CohortRequest]
    binary32_request_type: _Binary32RequestConstructor[View, Shape, Scalars, ParameterRequest]
    hybrid_request_type: _Q8RequestConstructor[View, Shape, Scalars, ParameterRequest]
    binary32_mismatch_message: str
    hybrid_mismatch_message: str
    activity_first: bool
    scalar_timing: StepScalarTiming

    def _state_mismatch(self, message: str) -> Exception:
        return self.state_types.build_error(
            OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH, message
        )

    def prepare[Authenticated: _AuthenticatedStepSource[object]](
        self,
        step_request: object,
        authenticate: Callable[[], Authenticated],
    ) -> tuple[Authenticated, set[object], CohortRequest]:
        """Validate the step request, collect occupied storage and build the cohort request."""

        if type(step_request) is not self.step_request_type:
            raise TypeError("optim.apply_step requires an exact native OptimizerStepRequest")
        authenticated = authenticate()
        occupied = occupied_optimizer_storage(
            (*authenticated.parameters.bindings, *authenticated.gradients.bindings),
            authenticated.state,
            binary32_type=self.state_types.binary32_moment,
        )
        ages = authenticated.state.cohort_ages
        product_request = self.advance_cohort_request_type(
            first_beta_product=cast(View, ages.first_beta_product.tensor_view),
            second_beta_product=cast(View, ages.second_beta_product.tensor_view),
            beta_one=authenticated.optimizer.beta_one,
            beta_two=authenticated.optimizer.beta_two,
            cohort_activity=authenticated.cohort_activity,
        )
        return authenticated, occupied, product_request

    def _is_binary32_program_moment(
        self, candidate: object
    ) -> TypeGuard[_Binary32ProgramMoment[View, Shape]]:
        return type(candidate) is self.state_types.binary32_moment

    def _is_q8_program_moment(self, candidate: object) -> TypeGuard[_Q8ProgramMoment[View, Shape]]:
        return type(candidate) is self.state_types.blockwise_moment

    def parameter_request(
        self,
        operands: ParameterProgramOperands[View, Shape, Scalars],
    ) -> ParameterRequest:
        """Select and construct one binary32 or hybrid blockwise step parameter request."""

        first, second = operands.first_moment, operands.second_moment
        if self._is_binary32_program_moment(first):
            if not self._is_binary32_program_moment(second):
                raise self._state_mismatch(self.binary32_mismatch_message)
            return self.binary32_request_type(
                **binary32_program_inputs(
                    (operands.parameter, operands.gradient),
                    (first, second),
                    (operands.first_beta_product, operands.second_beta_product),
                    (operands.read_scalars, operands.read_activity),
                    activity_first=self.activity_first,
                )
            )
        if not self._is_q8_program_moment(first) or not self._is_q8_program_moment(second):
            raise self._state_mismatch(self.hybrid_mismatch_message)
        return self.hybrid_request_type(
            **q8_program_inputs(
                (operands.parameter, operands.gradient),
                (first, second),
                (operands.first_beta_product, operands.second_beta_product),
                (operands.read_scalars, operands.read_activity),
                activity_first=self.activity_first,
            )
        )

    def build_parameter_request[Model, Descriptor, Optimizer](
        self,
        authenticated: _IndexedStepSource[View, Shape, Model, Descriptor, Optimizer],
        parameter_number: int,
        products: tuple[View, View],
        read_scalars: Callable[[Model, Descriptor, Optimizer], Scalars],
    ) -> ParameterRequest:
        """Project indexed step operands while preserving native scalar evaluation timing."""

        parameter = authenticated.parameters.bindings[parameter_number]
        gradient = authenticated.gradients.bindings[parameter_number]
        state = authenticated.state.parameter_states[parameter_number]
        if self.scalar_timing is StepScalarTiming.BEFORE_MOMENT_DISPATCH:
            scalars = read_scalars(
                authenticated.configuration.model_configuration,
                parameter.descriptor,
                authenticated.optimizer,
            )

            def resolve_scalars() -> Scalars:
                return scalars
        else:

            def resolve_scalars() -> Scalars:
                return read_scalars(
                    authenticated.configuration.model_configuration,
                    parameter.descriptor,
                    authenticated.optimizer,
                )

        def resolve_activity() -> CohortActivity:
            return authenticated.cohort_activity

        return self.parameter_request(
            ParameterProgramOperands(
                parameter=cast(_ProgramBinding[View, Shape], parameter),
                gradient=cast(_ProgramBinding[View, Shape], gradient),
                first_moment=state.first_moment,
                second_moment=state.second_moment,
                first_beta_product=products[0],
                second_beta_product=products[1],
                read_scalars=resolve_scalars,
                read_activity=resolve_activity,
            )
        )


class _FreezePayload(Protocol):
    @property
    def canonical_bytes(self) -> bytes: ...


class _StepGenerationParameters(Protocol):
    @property
    def parameter_generation_id(self) -> str: ...


class _StepGenerationGradients(Protocol):
    @property
    def configuration_sha256(self) -> str: ...

    @property
    def batch_identity(self) -> str: ...

    @property
    def source_parameter_generation_id(self) -> str: ...


class _StepGenerationState[Variant](Protocol):
    @property
    def optimizer_variant(self) -> Variant: ...

    @property
    def parameter_generation_id(self) -> str: ...


class _StepPublicationSource[Configuration, Variant](Protocol):
    @property
    def configuration(self) -> Configuration: ...

    @property
    def parameters(self) -> _StepGenerationParameters: ...

    @property
    def gradients(self) -> _StepGenerationGradients: ...

    @property
    def state(self) -> _StepGenerationState[Variant]: ...

    @property
    def freeze(self) -> _FreezePayload: ...


class _ViewBinding[View](Protocol):
    @property
    def tensor_view(self) -> View: ...


class _SnapshotWithBindings[View](Protocol):
    @property
    def bindings(self) -> tuple[_ViewBinding[View], ...]: ...


class _UpdatedAges(Protocol):
    @property
    def update_count(self) -> int: ...


def derive_apply_generation(
    authenticated: _StepPublicationSource[object, object],
    update_count: int,
    *,
    domain: bytes,
    order: ApplyGenerationOrder,
) -> str:
    """Derive freshness from consumed step authorities using the engine's digest order."""

    fields = (
        authenticated.parameters.parameter_generation_id,
        authenticated.gradients.configuration_sha256,
        authenticated.gradients.batch_identity,
        authenticated.gradients.source_parameter_generation_id,
        authenticated.state.parameter_generation_id,
    )
    count_bytes = update_count.to_bytes(8, "big")
    freeze_bytes = authenticated.freeze.canonical_bytes
    freeze_length = len(freeze_bytes).to_bytes(8, "big")
    framing = (
        (count_bytes, freeze_length, freeze_bytes)
        if order is ApplyGenerationOrder.UPDATE_COUNT_FIRST
        else (freeze_length, freeze_bytes, count_bytes)
    )
    return optimizer_apply_generation(domain, fields, framing)


@dataclass(frozen=True, slots=True, kw_only=True)
class StepResultPublisher[
    Configuration,
    Descriptor,
    Variant,
    View: _IdentifiedView[object],
    Tensor: _IdentifiedViewOwner[object],
    Receipt,
    Moment,
    Binding,
    ParameterState,
    Ages: _UpdatedAges,
    Snapshot: _SnapshotWithBindings[object],
    State,
    Identity,
    Result,
]:
    """Publish fresh parameter bindings, moments, cohort ages, generation and step result."""

    state_types: OptimizerStateTypes[View, Tensor, Receipt, Moment]
    binding_type: Callable[[Descriptor, View], Binding]
    parameter_state_type: Callable[[Descriptor, Moment, Moment], ParameterState]
    age_type: Callable[[Tensor, Tensor, int], Ages]
    snapshot_type: Callable[[str, tuple[Binding, ...]], Snapshot]
    state_type: Callable[
        [Variant, tuple[ParameterState, ...], Ages, str, tuple[View, ...], Identity], State
    ]
    result_type: Callable[[Snapshot, State], Result]
    state_identity: Callable[[Configuration], Identity]
    generation_domain: bytes
    generation_order: ApplyGenerationOrder

    def next_ages(self, previous_ages: _BetaProductPair[Tensor], receipt: Receipt) -> Ages:
        """Project both updated cohort beta products and increment the successful-apply count."""

        return self.state_types.next_cohort_ages(self.age_type, previous_ages, receipt)

    def parameter_outcome(
        self,
        descriptor: Descriptor,
        previous: _MomentPair[Moment],
        *,
        updated_parameter: View,
        receipt: Receipt,
    ) -> tuple[Binding, ParameterState]:
        """Project one updated parameter binding and its paired optimizer moments."""

        first, second = self.state_types.next_moments(previous, receipt)
        return (
            self.binding_type(descriptor, updated_parameter),
            self.parameter_state_type(descriptor, first, second),
        )

    def publish(
        self,
        authenticated: _StepPublicationSource[Configuration, Variant],
        *,
        parameter_bindings: tuple[Binding, ...],
        parameter_states: tuple[ParameterState, ...],
        ages: Ages,
    ) -> Result:
        """Publish the fresh parameter snapshot, matching state and step result."""

        generation = derive_apply_generation(
            authenticated,
            ages.update_count,
            domain=self.generation_domain,
            order=self.generation_order,
        )
        parameters = self.snapshot_type(generation, parameter_bindings)
        state = self.state_type(
            authenticated.state.optimizer_variant,
            parameter_states,
            ages,
            generation,
            tuple(cast(View, binding.tensor_view) for binding in parameters.bindings),
            self.state_identity(authenticated.configuration),
        )
        return self.result_type(parameters, state)
