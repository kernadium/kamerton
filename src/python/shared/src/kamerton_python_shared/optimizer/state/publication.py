"""One failure-atomic state publication operation through exact native constructors."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import ClassVar, Protocol, TypedDict, Unpack, cast

from kamerton_canonical.optimizer.neuron_reset.neuron_reset_event import NeuronResetEvent
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
)
from kamerton_python_shared.configuration.metadata import ParameterDescriptor
from kamerton_python_shared.data_type.storage import (
    SourceSnapshotFailure,
    require_generation_owners,
)
from kamerton_python_shared.optimizer.state._custody_protocols import (
    _CodedErrorType,
    _SourceBinding,
)
from kamerton_python_shared.optimizer.state.custody import (
    ParameterBindingRefusals,
    parameter_binding_reader,
)
from kamerton_python_shared.optimizer.state.error_codes import OptimizerStateErrorCode
from kamerton_python_shared.optimizer.state.inventory import (
    MomentInventoryFields,
    OptimizerStateInventoryFields,
    ParameterMomentInventoryFields,
)
from kamerton_python_shared.optimizer.state.variant import OptimizerVariant
from kamerton_python_shared.parameters.snapshot_ports import ParameterSourceReader


@dataclass(frozen=True, slots=True, kw_only=True)
class StateAndLedgerFields[State, Ledger]:
    """Unsealed state/ledger carrier; native bindings require their own exact state class."""

    optimizer_state: State
    neuron_reset_generation_ledger: Ledger
    _state_type: ClassVar[type[object]]
    _ledger_type: ClassVar[type[object]]

    def __post_init__(self) -> None:
        if type(self.optimizer_state) is not self._state_type:
            raise TypeError("optimizer_state must be an exact OptimizerState")
        if type(self.neuron_reset_generation_ledger) is not self._ledger_type:
            raise TypeError("neuron reset ledger must use its exact shared record type")


@dataclass(frozen=True, slots=True, kw_only=True)
class ResetResultFields[Parameters, StateLedger]:
    parameters: Parameters
    state_and_ledger: StateLedger
    neuron_reset_generation_ledger_payload: bytes
    neuron_reset_generation_ledger_sha256: str
    event: NeuronResetEvent
    event_payload: bytes
    event_sha256: str

    def publication_arguments[NextParameters](
        self, parameters: NextParameters
    ) -> ResetPublicationArguments[NextParameters, StateLedger]:
        """Project existing retained fields; the engine invokes its own native constructor."""

        return {
            "parameters": parameters,
            "state_and_ledger": self.state_and_ledger,
            "neuron_reset_generation_ledger_payload": self.neuron_reset_generation_ledger_payload,
            "neuron_reset_generation_ledger_sha256": self.neuron_reset_generation_ledger_sha256,
            "event": self.event,
            "event_payload": self.event_payload,
            "event_sha256": self.event_sha256,
        }

    def checked_publication_arguments[NextParameters: _ResultState, State: _ResultState](
        self,
        parameters: NextParameters,
        views: tuple[object, ...],
        state: State,
        retained_views: Callable[[State], tuple[object, ...]],
    ) -> ResetPublicationArguments[NextParameters, StateLedger]:
        """Check retained generation/owners after native registry construction, then project."""

        retained_parameter_views = retained_views(state)
        require_generation_owners(
            (parameters.parameter_generation_id, state.parameter_generation_id),
            (views, retained_parameter_views),
            lambda: ValueError("optimizer reset result generation or parameter owner differs"),
        )
        return self.publication_arguments(parameters)


class ResetLedgerConstructor[State, Ledger](Protocol):
    def __call__(
        self,
        *,
        optimizer_state: State,
        neuron_reset_generation_ledger: NeuronResetGenerationLedger,
    ) -> Ledger: ...


class ResetResultConstructor[Parameters, Ledger, Result](Protocol):
    def __call__(
        self, **fields: Unpack[ResetPublicationArguments[Parameters, Ledger]]
    ) -> Result: ...


class ResetPublicationContext[Parameters](Protocol):
    @property
    def parameters(self) -> Parameters: ...

    @property
    def configuration(self) -> object: ...

    @property
    def parameter_plan(self) -> object: ...


class ResetPublicationState(Protocol):
    @property
    def optimizer_variant(self) -> OptimizerVariant: ...


class ResetPublicationCurrent(Protocol):
    @property
    def optimizer_state(self) -> ResetPublicationState: ...


class ResetPublicationSource[Parameters](Protocol):
    @property
    def context(self) -> ResetPublicationContext[Parameters]: ...

    @property
    def current(self) -> ResetPublicationCurrent: ...

    @property
    def post_parameter_generation_id(self) -> str: ...

    @property
    def post_ledger(self) -> NeuronResetGenerationLedger: ...

    @property
    def post_ledger_payload(self) -> bytes: ...

    @property
    def post_ledger_sha256(self) -> str: ...

    @property
    def event(self) -> NeuronResetEvent: ...

    @property
    def event_payload(self) -> bytes: ...

    @property
    def event_sha256(self) -> str: ...


class ResetPublicationArguments[Parameters, StateLedger](TypedDict):
    parameters: Parameters
    state_and_ledger: StateLedger
    neuron_reset_generation_ledger_payload: bytes
    neuron_reset_generation_ledger_sha256: str
    event: NeuronResetEvent
    event_payload: bytes
    event_sha256: str


class _ResultState(Protocol):
    @property
    def parameter_generation_id(self) -> str: ...


class _OptimizerStepResult[View, State](Protocol):
    @property
    def parameters(self) -> _ParameterSnapshot[View]: ...

    @property
    def optimizer_state(self) -> State: ...


@dataclass(frozen=True, slots=True)
class OptimizerStepAdoption[Plan, View, Parameters: _ResultState, State: _ResultState]:
    """Native adoption constructors and named failure translation, not new authority."""

    read_plan: Callable[[], Plan]
    construct_parameters: Callable[[Plan, tuple[View, ...], str], Parameters]
    retained_views: Callable[[State], tuple[View, ...]]
    preserved_errors: tuple[type[Exception], ...]
    refusal: Callable[[str], Exception]

    def adopt(self, result: _OptimizerStepResult[View, State]) -> tuple[Parameters, State]:
        """Adopt a complete generation through native constructors inside one failure boundary."""

        try:
            plan = self.read_plan()
            views = tuple(binding.tensor_view for binding in result.parameters.bindings)
            parameters = self.construct_parameters(
                plan, views, result.parameters.parameter_generation_id
            )
            require_generation_owners(
                (
                    parameters.parameter_generation_id,
                    result.optimizer_state.parameter_generation_id,
                ),
                (views, self.retained_views(result.optimizer_state)),
                lambda: ValueError("optimizer result generation or parameter owner differs"),
            )
            return parameters, result.optimizer_state
        except self.preserved_errors:
            raise
        except (AttributeError, MemoryError, RuntimeError, TypeError, ValueError) as error:
            raise self.refusal(
                "runner could not atomically adopt the complete optimizer result"
            ) from error


class _NamedTensorSpec(Protocol):
    @property
    def canonical_name(self) -> str: ...


class _Compatibility(Protocol):
    @property
    def optimizer_variant(self) -> str: ...


class _Identity(Protocol):
    @property
    def compatibility(self) -> _Compatibility: ...


class _ParameterBinding[View](Protocol):
    @property
    def tensor_view(self) -> View: ...


class _ParameterSnapshot[View](Protocol):
    @property
    def parameter_generation_id(self) -> str: ...

    @property
    def bindings(self) -> tuple[_ParameterBinding[View], ...]: ...


@dataclass(frozen=True, slots=True)
class StatePublicationFactory[
    Descriptor,
    Tensor,
    Binary32Moment,
    BlockwiseMoment,
    ParameterState,
    Ages,
    View,
    Identity: _Identity,
    State,
]:
    """Bindings preserve native receipt admission and state construction, not new authority."""

    moments: tuple[Callable[[Tensor], Binary32Moment], Callable[[Tensor, Tensor], BlockwiseMoment]]
    parameter: Callable[
        [Descriptor, Binary32Moment | BlockwiseMoment, Binary32Moment | BlockwiseMoment],
        ParameterState,
    ]
    ages: Callable[[Tensor, Tensor, int], Ages]
    state: Callable[
        [OptimizerVariant, tuple[ParameterState, ...], Ages, str, tuple[View, ...], Identity], State
    ]
    error_type: Callable[[OptimizerStateErrorCode, str], Exception]

    def publish[Spec: _NamedTensorSpec](
        self,
        inventory: OptimizerStateInventoryFields[
            ParameterMomentInventoryFields[Descriptor, MomentInventoryFields[Spec]], Spec
        ],
        tensors: Mapping[str, Tensor],
        parameters: _ParameterSnapshot[View],
        update_count: int,
        identity: Identity,
    ) -> State:
        """Build moments, age roots and the complete state inside the original catch boundary."""

        try:
            parameter_states = tuple(
                self.parameter(
                    parameter.descriptor,
                    parameter.first_moment.materialized_state(tensors, self.moments),
                    parameter.second_moment.materialized_state(tensors, self.moments),
                )
                for parameter in inventory.parameter_moments
            )
            ages = self.ages(
                tensors[inventory.first_beta_product.canonical_name],
                tensors[inventory.second_beta_product.canonical_name],
                update_count,
            )
            return self.state(
                OptimizerVariant(identity.compatibility.optimizer_variant),
                parameter_states,
                ages,
                parameters.parameter_generation_id,
                tuple(binding.tensor_view for binding in parameters.bindings),
                identity,
            )
        except (AttributeError, KeyError, MemoryError, TypeError, ValueError) as error:
            raise self.error_type(
                OptimizerStateErrorCode.RESULT_PUBLICATION_FAILED,
                "complete optimizer-state publication failed",
            ) from error


def optimizer_parameter_source_reader[
    Binding: _SourceBinding[ParameterDescriptor],
    Snapshot,
](
    binding_and_dtype: tuple[type[Binding], object],
    snapshot_type: type[Snapshot],
    source_errors: tuple[type[Exception], ...],
    error_type: type[Exception],
) -> ParameterSourceReader[ParameterDescriptor, Binding, Snapshot, OptimizerStateErrorCode]:
    """Bind the standard fresh-state parameter source reader to engine-owned classes."""

    binding_type, fp32_dtype = binding_and_dtype
    build_error = cast(_CodedErrorType, error_type)
    binding_reader = parameter_binding_reader(
        binding_type,
        fp32_dtype,
        ParameterBindingRefusals(
            error_type,
            partial(build_error, OptimizerStateErrorCode.PARAMETER_PLAN_MISMATCH),
        ),
    )
    return ParameterSourceReader(
        snapshot_type,
        SourceSnapshotFailure(
            source_errors,
            partial(build_error, OptimizerStateErrorCode.PARAMETER_SOURCE_FAILED),
            "optim.create_state could not authenticate the parameter source",
        ),
        partial(
            binding_reader.require_source,
            incomplete=partial(build_error, OptimizerStateErrorCode.PARAMETER_SOURCE_FAILED),
        ),
        (
            build_error,
            (
                OptimizerStateErrorCode.PARAMETER_SOURCE_FAILED,
                OptimizerStateErrorCode.PARAMETER_PLAN_MISMATCH,
                OptimizerStateErrorCode.INVALID_PARAMETER_GENERATION,
            ),
        ),
    )
