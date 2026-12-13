"""Reset wire values; native engines retain admission and generation-domain identities."""

import hashlib
import hmac
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Literal, Protocol, TypedDict, cast

import rfc8785
from kamerton_canonical.configuration import ParameterShapePlan
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_event import (
    NeuronResetEvent,
    NeuronResetEventSlice,
    encode_neuron_reset_event,
    neuron_reset_event_sha256,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
    decode_neuron_reset_generation_ledger,
    encode_neuron_reset_generation_ledger,
    neuron_reset_generation_ledger_sha256,
)
from kamerton_canonical.optimizer.ports import (
    OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
    OptimizerResetSelection,
    optimizer_reset_prng_semantics_id,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_reset_records import (
    reset_slice_sha256,
    snapshot_reset_request_fields,
)
from kamerton_canonical.runner.protocol.consumed_versions import neuron_reset_event_versions
from kamerton_python_shared.configuration.identity_metadata import require_lower_sha256
from kamerton_python_shared.data_type.storage import SourceSnapshotFailure
from kamerton_python_shared.optimizer.state.error_codes import OptimizerStateErrorCode
from kamerton_python_shared.optimizer.state.publication import (
    ResetPublicationContext,
    ResetPublicationCurrent,
    ResetResultFields,
)
from kamerton_python_shared.optimizer.state.registry_capture import _ParameterGeneration
from kamerton_python_shared.optimizer.state.values import optimizer_reset_generation
from kamerton_python_shared.optimizer.state.variant import OptimizerVariant

type ResetTensorAxis = Literal[0, 1]


@dataclass(frozen=True, slots=True, kw_only=True)
class ResetPortsFields[Initialization, MaterialProvider, DeviceOperations]:
    """Bind initialization lineage, reset material provider, and engine device operations."""

    initialization_record: Initialization
    reset_material_provider: MaterialProvider
    device_operations: DeviceOperations


class AuthenticatedResetArguments[Context, Current, Slice](TypedDict):
    context: Context
    current: Current
    slices: tuple[Slice, ...]
    post_parameter_generation_id: str
    post_ledger: NeuronResetGenerationLedger
    post_ledger_payload: bytes
    post_ledger_sha256: str
    event: NeuronResetEvent
    event_payload: bytes
    event_sha256: str


@dataclass(frozen=True, slots=True)
class AuthenticatedResetFields[Context, Current, Slice]:
    """Hold authenticated reset authority and publication records before device work."""

    context: Context
    current: Current
    slices: tuple[Slice, ...]
    post_parameter_generation_id: str
    post_ledger: NeuronResetGenerationLedger
    post_ledger_payload: bytes
    post_ledger_sha256: str
    event: NeuronResetEvent
    event_payload: bytes
    event_sha256: str

    def arguments(self) -> AuthenticatedResetArguments[Context, Current, Slice]:
        return {
            "context": self.context,
            "current": self.current,
            "slices": self.slices,
            "post_parameter_generation_id": self.post_parameter_generation_id,
            "post_ledger": self.post_ledger,
            "post_ledger_payload": self.post_ledger_payload,
            "post_ledger_sha256": self.post_ledger_sha256,
            "event": self.event,
            "event_payload": self.event_payload,
            "event_sha256": self.event_sha256,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class ResetRequestFields:
    configuration_identity: str
    configuration_digest: str
    current_parameter_generation_id: str
    parameter_seed_identity: str
    selected_coordinates: tuple[tuple[int, int], ...]
    neuron_reset_generation_ledger_payload: bytes
    neuron_reset_generation_ledger_sha256: str
    initialization_event_identity_sha256: str
    action_identity_sha256: str
    policy_identity_sha256: str | None
    prng_semantics_id: str


def snapshot_reset_request[Request: ResetRequestFields](
    value: object,
    request_type: type[Request],
    failure: SourceSnapshotFailure,
    exact_message: str,
) -> Request:
    """Copy exact admitted native request fields inside the original constructor catch scope."""

    if type(value) is not request_type:
        raise failure.refusal(exact_message)
    try:
        return request_type(**snapshot_reset_request_fields(value))
    except failure.caught_errors as error:
        raise failure.refusal(failure.message) from error


def require_reset_sha256(value: object, role: str, refusal: Callable[[str], Exception]) -> str:
    """Retain exact lowercase text admission and the caller's native refusal."""

    return require_lower_sha256(value, refusal, f"optimizer reset {role} must be lowercase SHA-256")


def require_reset_scope(
    request: ResetRequestFields,
    expected: tuple[Callable[[], str], Callable[[], str], Callable[[], str]],
    refusal: Callable[[str], Exception],
) -> None:
    """Join captured scope fields; deferred reads preserve native short-circuit ordering."""

    configuration_digest, parameter_generation, parameter_seed = expected
    if (
        type(request.configuration_identity) is not str
        or request.configuration_identity != OPTIMIZER_RESET_CONFIGURATION_IDENTITY
        or require_reset_sha256(request.configuration_digest, "configuration digest", refusal)
        != configuration_digest()
        or require_reset_sha256(
            request.current_parameter_generation_id, "parameter generation", refusal
        )
        != parameter_generation()
        or type(request.parameter_seed_identity) is not str
        or request.parameter_seed_identity != parameter_seed()
        or type(request.prng_semantics_id) is not str
        or request.prng_semantics_id != optimizer_reset_prng_semantics_id()
    ):
        raise refusal(
            "optimizer reset authority differs from configuration, generation, seed, or PRNG"
        )


def authenticate_reset_ledgers(
    plan: ParameterShapePlan,
    read_current: Callable[[], NeuronResetGenerationLedger],
    request: ResetRequestFields,
    advance: Callable[[NeuronResetGenerationLedger], NeuronResetGenerationLedger],
    refusal: Callable[[str], Exception],
) -> tuple[NeuronResetGenerationLedger, NeuronResetGenerationLedger]:
    """Join exact captured ledger bytes before the native engine's own advance callback."""

    payload = request.neuron_reset_generation_ledger_payload
    expected_digest = require_reset_sha256(
        request.neuron_reset_generation_ledger_sha256, "ledger digest", refusal
    )
    if type(payload) is not bytes or not hmac.compare_digest(
        neuron_reset_generation_ledger_sha256(payload), expected_digest
    ):
        raise refusal("optimizer reset ledger bytes do not match their identity")
    prior = decode_neuron_reset_generation_ledger(plan, payload)
    if (
        type(read_current()) is not NeuronResetGenerationLedger
        or read_current() != prior
        or encode_neuron_reset_generation_ledger(plan, read_current()) != payload
        or prior.initialization_event_identity_sha256
        != request.initialization_event_identity_sha256
    ):
        raise refusal("optimizer reset ledger differs from current state or initialization lineage")
    return prior, advance(prior)


@dataclass(frozen=True, slots=True)
class ResetTensorMaterialFields[Shape]:
    parameter_name: str
    axis: Literal[0, 1]
    fixed_index: int
    shape: Shape
    payload: bytes
    payload_sha256: str


@dataclass(frozen=True, slots=True)
class ResetMaterialSnapshot[Shape, Material]:
    """Capture identical FP32 bytes; allocation/construction failures are typed refusals."""

    shape: Callable[[tuple[int, ...]], Shape]
    construct: Callable[[str, Literal[0, 1], int, Shape, bytes, str], Material]
    refusal: Callable[[str], Exception]

    def capture(
        self, parameter_name: str, axis: Literal[0, 1], fixed_index: int, payload: bytes
    ) -> Material:
        try:
            shape = self.shape((len(payload) // 4,))
            digest = reset_slice_sha256(parameter_name, payload)
            return self.construct(parameter_name, axis, fixed_index, shape, payload, digest)
        except (AttributeError, MemoryError, TypeError, ValueError) as error:
            raise self.refusal(
                "authenticated optimizer reset material cannot form exact fp32 bytes"
            ) from error


@dataclass(frozen=True, slots=True)
class ResetSliceFields[Material]:
    selection: OptimizerResetSelection
    up_projection_row: Material
    gate_projection_row: Material
    down_projection_column: Material


def reset_tensor_materials[Material](
    slices: tuple[ResetSliceFields[Material], ...],
) -> tuple[Material, ...]:
    """Flatten authenticated up/gate/down materials in the original slice order."""

    return tuple(
        material
        for reset_slice in slices
        for material in (
            reset_slice.up_projection_row,
            reset_slice.gate_projection_row,
            reset_slice.down_projection_column,
        )
    )


@dataclass(frozen=True, slots=True)
class ResetEventSourceJoin:
    incoming_generation: str
    action_identity: Callable[[], str]
    pre_ledger: Callable[[], bytes]


def reset_event_matches_transaction[Parameters, StateLedger](
    event: NeuronResetEvent,
    result: ResetResultFields[Parameters, StateLedger],
    source: ResetEventSourceJoin,
    ledger: bytes,
) -> bool:
    """Compare existing event/ledger fields lazily; native callers retain all state admission."""

    return (
        event.pre_parameter_generation_id == source.incoming_generation
        and event.action_identity_sha256 == source.action_identity()
        and event.pre_neuron_reset_generation_ledger_sha256
        == hashlib.sha256(source.pre_ledger()).hexdigest()
        and event.post_neuron_reset_generation_ledger_sha256 == hashlib.sha256(ledger).hexdigest()
        and ledger == result.neuron_reset_generation_ledger_payload
        and hashlib.sha256(result.event_payload).hexdigest() == result.event_sha256
    )


class _MaterialDigest(Protocol):
    @property
    def payload_sha256(self) -> str: ...


class _ResetSlice(Protocol):
    @property
    def selection(self) -> OptimizerResetSelection: ...

    @property
    def up_projection_row(self) -> _MaterialDigest: ...

    @property
    def gate_projection_row(self) -> _MaterialDigest: ...

    @property
    def down_projection_column(self) -> _MaterialDigest: ...


def post_generation_projection(unbound: NeuronResetEvent) -> bytes:
    """Render the existing full event with its post-generation key omitted, never null."""

    projection = cast(dict[str, object], json.loads(encode_neuron_reset_event(unbound)))
    del projection["post_parameter_generation_id"]
    return rfc8785.dumps(cast(Any, projection))


def reset_event_slice(materialized: _ResetSlice) -> NeuronResetEventSlice:
    """Project already-authenticated native slice digests without generating reset material."""

    selection = materialized.selection
    return NeuronResetEventSlice(
        block_number=selection.block_number,
        intermediate_index=selection.intermediate_index,
        update_cohort_ordinal=selection.update_cohort_ordinal,
        neuron_reset_generation=selection.neuron_reset_generation,
        up_projection_row_sha256=materialized.up_projection_row.payload_sha256,
        gate_projection_row_sha256=materialized.gate_projection_row.payload_sha256,
        down_projection_column_sha256=materialized.down_projection_column.payload_sha256,
    )


@dataclass(frozen=True, slots=True)
class ResetRecordBuilder:
    """Existing wire projection from admitted facts; no live state or reset execution authority."""

    optimizer_variant: OptimizerVariant
    pre_parameter_generation_id: str
    derive_generation: Callable[[NeuronResetEvent], str]
    refusal: Callable[[str], Exception]

    def build(
        self,
        request: ResetRequestFields,
        slices: Iterable[_ResetSlice],
        post_ledger_sha256: str,
    ) -> tuple[str, NeuronResetEvent, bytes, str]:
        unbound = NeuronResetEvent(
            consumed_versions=neuron_reset_event_versions(),
            action_identity_sha256=request.action_identity_sha256,
            initialization_event_identity_sha256=request.initialization_event_identity_sha256,
            policy_identity_sha256=request.policy_identity_sha256,
            parameter_seed=request.parameter_seed_identity,
            optimizer_variant=self.optimizer_variant.wire_value,
            selected_slices=tuple(reset_event_slice(value) for value in slices),
            pre_parameter_generation_id=self.pre_parameter_generation_id,
            # Contract: PROTOCOL-001 omits this key from the derivation, not a null value.
            post_parameter_generation_id="0" * 64,
            pre_neuron_reset_generation_ledger_sha256=request.neuron_reset_generation_ledger_sha256,
            post_neuron_reset_generation_ledger_sha256=post_ledger_sha256,
        )
        post_generation = self.derive_generation(unbound)
        if post_generation == self.pre_parameter_generation_id:
            raise self.refusal("optimizer reset did not advance parameter generation")
        event = replace(unbound, post_parameter_generation_id=post_generation)
        event_payload = encode_neuron_reset_event(event)
        return post_generation, event, event_payload, neuron_reset_event_sha256(event_payload)


@dataclass(frozen=True, slots=True)
class ResetRequestReader[Request: ResetRequestFields]:
    """Bind exact native request construction and invalid-artifact refusals once."""

    request_type: type[Request]
    refusal: Callable[[str], Exception]

    def snapshot(self, value: object) -> Request:
        return snapshot_reset_request(
            value,
            self.request_type,
            SourceSnapshotFailure(
                (AttributeError, TypeError, ValueError),
                self.refusal,
                "optimizer reset request is incomplete",
            ),
            "optim.reset_state requires an exact OptimizerResetRequest",
        )

    def sha256(self, value: object, role: str) -> str:
        return require_reset_sha256(value, role, self.refusal)


@dataclass(frozen=True, slots=True)
class ResetRecordPolicy:
    """Bind one engine's reset-generation domain prefix and publication refusal."""

    domain: bytes
    error_type: Callable[[OptimizerStateErrorCode, str], Exception]

    def derive_post_generation(self, unbound: NeuronResetEvent) -> str:
        return optimizer_reset_generation(self.domain, post_generation_projection(unbound))

    def build_reset_records(
        self,
        context: ResetPublicationContext[_ParameterGeneration],
        current: ResetPublicationCurrent,
        request: ResetRequestFields,
        slices: Iterable[_ResetSlice],
        post_ledger_sha256: str,
    ) -> tuple[str, NeuronResetEvent, bytes, str]:
        return ResetRecordBuilder(
            current.optimizer_state.optimizer_variant,
            context.parameters.parameter_generation_id,
            self.derive_post_generation,
            partial(self.error_type, OptimizerStateErrorCode.RESULT_PUBLICATION_FAILED),
        ).build(request, slices, post_ledger_sha256)


@dataclass(frozen=True, slots=True)
class ResetPublicationReader[
    Model,
    Context: ResetPublicationContext[_ParameterGeneration],
    Current: ResetPublicationCurrent,
    Provider,
    Slice: _ResetSlice,
]:
    """Bind static reset ledger, selection, and slice materialization readers once."""

    policy: ResetRecordPolicy
    read_plans: Callable[[Context], tuple[Model, ParameterShapePlan, ParameterShapePlan]]
    read_ledger: Callable[[Current], NeuronResetGenerationLedger]
    advance_ledger: Callable[
        [Model, NeuronResetGenerationLedger, tuple[tuple[int, int], ...]],
        NeuronResetGenerationLedger,
    ]
    select_cohorts: Callable[
        [
            Model,
            tuple[tuple[int, int], ...],
            NeuronResetGenerationLedger,
            NeuronResetGenerationLedger,
        ],
        tuple[OptimizerResetSelection, ...],
    ]
    materialize_slices: Callable[
        [
            tuple[Model, ParameterShapePlan],
            ResetRequestFields,
            tuple[OptimizerResetSelection, ...],
            Provider,
        ],
        tuple[Slice, ...],
    ]

    def authenticate(
        self,
        context: Context,
        current: Current,
        request: ResetRequestFields,
        provider: Provider,
    ) -> AuthenticatedResetFields[Context, Current, Slice]:
        """Authenticate ledgers, cohorts, slice material, and post-reset wire records."""

        model, material_plan, ledger_plan = self.read_plans(context)
        invalid = partial(self.policy.error_type, OptimizerStateErrorCode.INVALID_ARTIFACT)
        prior, advanced = authenticate_reset_ledgers(
            ledger_plan,
            lambda: self.read_ledger(current),
            request,
            lambda prior_ledger: self.advance_ledger(
                model, prior_ledger, request.selected_coordinates
            ),
            invalid,
        )
        selections = self.select_cohorts(model, request.selected_coordinates, prior, advanced)
        if len(selections) != len(request.selected_coordinates):
            raise invalid("optimizer reset selections do not advance exactly once")
        slices = self.materialize_slices((model, material_plan), request, selections, provider)
        post_payload = encode_neuron_reset_generation_ledger(ledger_plan, advanced)
        post_sha256 = neuron_reset_generation_ledger_sha256(post_payload)
        generation, event, event_payload, event_sha256 = self.policy.build_reset_records(
            context, current, request, slices, post_sha256
        )
        return AuthenticatedResetFields(
            context,
            current,
            slices,
            generation,
            advanced,
            post_payload,
            post_sha256,
            event,
            event_payload,
            event_sha256,
        )
