"""Checking-only persisted-state joins, with native admission and construction retained.

These readers operate on authenticated bytes/DTOs. They neither load native state
nor execute the canonical optimizer; consumers retain typed refusal boundaries.
"""

import struct
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from kamerton_canonical.configuration import (
    ConfigurationRecord,
    model_sha256,
    plan_parameter_shapes,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_event import NeuronResetEvent
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
    decode_neuron_reset_generation_ledger,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    OptimizerStateArtifact,
    decode_optimizer_state_artifact,
    payload_identity,
)
from kamerton_canonical.runner.protocol.initialization_record import (
    InitializationRecord,
    decode_initialization_record,
)
from kamerton_canonical.runner.protocol.record_identity import same_initial_payload
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)
from kamerton_python_shared.producer_records.state_joins import StateLineage


@dataclass(frozen=True, slots=True)
class InitialStateFields[Parameters, Payloads, Record]:
    canonical: ConfigurationRecord
    parameters: Parameters
    descriptor: OptimizerStateArtifact
    optimizer_payloads: Payloads
    records: tuple[Record, ...]
    initialization: InitializationRecord
    ledger: NeuronResetGenerationLedger


@dataclass(frozen=True, slots=True)
class DecodedStateMembers[Record]:
    descriptor: OptimizerStateArtifact
    records: tuple[Record, ...]
    ledger: NeuronResetGenerationLedger
    initialization: InitializationRecord


class _PayloadConstructor[Payloads](Protocol):
    def __call__(
        self,
        *,
        descriptor_bytes: bytes,
        state_tensorpack_bytes: bytes,
        neuron_reset_generation_ledger_bytes: bytes,
    ) -> Payloads: ...


def initial_state_fields[Parameters, Payloads, Record](
    canonical: ConfigurationRecord,
    parameters: Parameters,
    payloads: Mapping[str, bytes],
    members: DecodedStateMembers[Record],
    construct_payloads: _PayloadConstructor[Payloads],
) -> InitialStateFields[Parameters, Payloads, Record]:
    """Assemble private data-only captured fields; never construct a sealed native authority."""

    return InitialStateFields(
        canonical,
        parameters,
        members.descriptor,
        construct_payloads(
            descriptor_bytes=payloads["optimizer_state"],
            state_tensorpack_bytes=payloads["optimizer_state_tensorpack"],
            neuron_reset_generation_ledger_bytes=payloads["neuron_reset_ledger"],
        ),
        members.records,
        members.initialization,
        members.ledger,
    )


@dataclass(frozen=True, slots=True)
class StateMemberReaders[Record]:
    require_identity: Callable[[OptimizerStateArtifact], None]
    state_records: Callable[[bytes, str], tuple[Record, ...]]
    refusal: Callable[[str], Exception]


@dataclass(frozen=True, slots=True)
class HistoricalResetReaders:
    authenticate_event: Callable[[RequestArtifactReference, bytes, str], NeuronResetEvent]
    require_ledger: Callable[[NeuronResetEvent, dict[str, RequestArtifactReference]], None]

    @classmethod
    def for_state[Configuration, Parameters, Payloads, Record](
        cls,
        configuration: Configuration,
        state: InitialStateFields[Parameters, Payloads, Record],
        authenticate_event: _ResetEventAuthenticator[Configuration],
        require_ledger: Callable[
            [
                Configuration,
                NeuronResetEvent,
                NeuronResetGenerationLedger,
                InitializationRecord,
                dict[str, RequestArtifactReference],
            ],
            None,
        ],
    ) -> HistoricalResetReaders:
        """Bind retained ledger/initialization records, without regenerating reset evidence."""

        return cls(
            lambda reference, payload, seed: authenticate_event(
                configuration, reference, payload, expected_seed=seed
            ),
            lambda event, references: require_ledger(
                configuration, event, state.ledger, state.initialization, references
            ),
        )


class _ResetEventAuthenticator[Configuration](Protocol):
    def __call__(
        self,
        configuration: Configuration,
        reference: RequestArtifactReference,
        payload: bytes,
        *,
        expected_seed: str | None,
    ) -> NeuronResetEvent: ...


def historical_reset_event[Parameters, Payloads, Record](
    request: ParsedRequest,
    state: InitialStateFields[Parameters, Payloads, Record],
    payloads: Mapping[str, bytes],
    readers: HistoricalResetReaders,
    refusal: Callable[[str], Exception],
) -> NeuronResetEvent | None:
    """Select actual authenticated history; never synthesize or replay reset state."""

    references = {item.name: item for item in request.inputs}
    has_history = require_initialization_lineage(
        state.canonical, state.ledger, state.initialization, references, refusal
    )
    if not has_history:
        return None
    event = readers.authenticate_event(
        references["last_reset_event"],
        payloads["last_reset_event"],
        state.initialization.parameter_seed,
    )
    readers.require_ledger(event, references)
    return event


@dataclass(frozen=True, slots=True)
class InitialStateRefusals:
    """Native callers retain their distinct unsupported-versus-invalid fresh-state policies."""

    non_initial: Callable[[], Exception]
    invalid: Callable[[str], Exception]


def decode_state_members[Record](
    canonical: ConfigurationRecord,
    references: Mapping[str, RequestArtifactReference],
    payloads: Mapping[str, bytes],
    readers: StateMemberReaders[Record],
) -> DecodedStateMembers[Record]:
    """Preserve descriptor→compatibility→members→records→ledger→initialization order."""

    descriptor = decode_optimizer_state_artifact(
        payloads["optimizer_state"],
        expected_byte_count=len(payloads["optimizer_state"]),
        expected_sha256=references["optimizer_state"].sha256,
    )
    readers.require_identity(descriptor)
    if descriptor.state_tensorpack != payload_identity(
        payloads["optimizer_state_tensorpack"]
    ) or descriptor.neuron_reset_generation_ledger != payload_identity(
        payloads["neuron_reset_ledger"]
    ):
        raise readers.refusal("optimizer descriptor does not bind the supplied state and ledger")
    records = readers.state_records(
        payloads["optimizer_state_tensorpack"], references["optimizer_state_tensorpack"].sha256
    )
    ledger = decode_neuron_reset_generation_ledger(
        plan_parameter_shapes(canonical.model_configuration), payloads["neuron_reset_ledger"]
    )
    initialization = decode_initialization_record(
        payloads["initialization_record"],
        expected_byte_count=len(payloads["initialization_record"]),
        expected_sha256=references["initialization_record"].sha256,
    )
    return DecodedStateMembers(descriptor, records, ledger, initialization)


def require_initialization_lineage(
    canonical: ConfigurationRecord,
    ledger: NeuronResetGenerationLedger,
    initialization: InitializationRecord,
    references: Mapping[str, RequestArtifactReference],
    refusal: Callable[[str], Exception],
) -> bool:
    """Return actual history presence after the exact required role and initial binding joins."""

    has_history = bool(ledger.neuron_reset_generation_entries)
    if ("last_reset_event" in references) != has_history:
        raise refusal("last_reset_event is required exactly when reset history is nonempty")
    if ledger.initialization_event_identity_sha256 != references[
        "initialization_record"
    ].sha256 or initialization.model_sha256 != model_sha256(canonical.model_configuration):
        raise refusal("optimizer initialization record and ledger lineage differ")
    return has_history


def require_initial_parameter_join[Parameters, Payloads, Record](
    state: InitialStateFields[Parameters, Payloads, Record],
    parameter_fingerprint: Callable[[], str],
    references: Mapping[str, RequestArtifactReference],
    refusal: Callable[[str], Exception],
) -> None:
    """Compare initial DTO identities only, after the caller's native history refusal."""

    descriptor, initialization, ledger = state.descriptor, state.initialization, state.ledger
    if (
        ledger.initialization_event_identity_sha256 != references["initialization_record"].sha256
        or initialization.model_sha256 != model_sha256(state.canonical.model_configuration)
        or descriptor.parameter_generation_id != initialization.parameter_generation_id
        or descriptor.parameter_generation_id != parameter_fingerprint()
        or not same_initial_payload(references["parameters"], initialization.parameter_tensorpack)
        or not same_initial_payload(
            references["optimizer_state_tensorpack"],
            initialization.initial_state_tensorpack_or_null,
        )
    ):
        raise refusal("initial state, parameter fingerprint, record or ledger lineage differs")


def require_fresh_initial_join[Parameters: _ParameterIdentities, Payloads, Record](
    request: ParsedRequest,
    state: InitialStateFields[Parameters, Payloads, Record],
    failures: InitialStateRefusals,
) -> None:
    """Join the original initial records with native-selected historical-state refusal."""

    references = {reference.name: reference for reference in request.inputs}
    if state.ledger.neuron_reset_generation_entries:
        raise failures.non_initial()
    require_initial_parameter_join(
        state, lambda: state.parameters.parameter_fingerprint, references, failures.invalid
    )


class _NamedPayload(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def payload(self) -> bytes: ...


def fresh_state_records[Record: _NamedPayload](
    records: tuple[Record, ...], non_initial: Callable[[], Exception]
) -> dict[str, Record]:
    """Read the authenticated counter before native inventory construction, with native policy."""

    by_name = {record.name: record for record in records}
    update_count = struct.unpack("<Q", by_name["optimizer_state.update_count"].payload)[0]
    if update_count != 0:
        raise non_initial()
    return by_name


def require_fresh_state_storage[Record: _NamedPayload, Spec](
    records: tuple[Record, ...],
    non_initial: Callable[[], Exception],
    read_specs: Callable[[], tuple[Spec, ...]],
    require_patterns: Callable[[Mapping[str, Record], tuple[Spec, ...]], None],
) -> None:
    """Check the captured counter before constructing the native inventory and byte patterns."""

    by_name = fresh_state_records(records, non_initial)
    require_patterns(by_name, read_specs())


_FP32_EXPONENT_MASK = 0x7F80_0000  # Contract: IEEE binary32 all-ones exponent.


def require_finite_binary32_records[Record: _NamedPayload](
    records: tuple[Record, ...],
    is_binary32: Callable[[Record], bool],
    non_finite: Callable[[], Exception],
) -> None:
    """Check actual retained words; native readers retain dtype identity and typed exit3 refusal."""

    for record in records:
        if is_binary32(record) and any(
            bits & _FP32_EXPONENT_MASK == _FP32_EXPONENT_MASK
            for (bits,) in struct.iter_unpack("<I", record.payload)
        ):
            raise non_finite()


def training_update_count(
    records: tuple[_NamedPayload, ...], verb: str, refusal: Callable[[str], Exception]
) -> int:
    """Read the retained UINT64 word, guarding only updating verbs against overflow."""

    count: int = struct.unpack(
        "<Q", next(item for item in records if item.name == "optimizer_state.update_count").payload
    )[0]
    if verb in ("train", "train-step") and count == (1 << 64) - 1:
        raise refusal("optimizer update_count would overflow UINT64")
    return count


class _ParameterIdentities(Protocol):
    @property
    def parameter_generation_id(self) -> str: ...

    @property
    def parameter_fingerprint(self) -> str: ...


@dataclass(frozen=True, slots=True)
class TrainingStateReaders[Parameters: _ParameterIdentities]:
    historical_event: Callable[[], NeuronResetEvent | None]
    require_fresh: Callable[[], None]
    require_initial_join: Callable[[], None]
    producer_parameters: Callable[[int, NeuronResetEvent | None], Parameters]

    def authenticate[Payloads, Record: _NamedPayload](
        self,
        request: ParsedRequest,
        state: InitialStateFields[Parameters, Payloads, Record],
        refusal: Callable[[str], Exception],
    ) -> tuple[InitialStateFields[Parameters, Payloads, Record], int]:
        return authenticated_training_state(request, state, self, refusal)

    @classmethod
    def adopt[Configuration, Payloads, Record: _NamedPayload](
        cls,
        request_context: tuple[ParsedRequest, Configuration],
        state: InitialStateFields[Parameters, Payloads, Record],
        context: tuple[Path, Mapping[str, bytes]],
        readers: tuple[
            Callable[
                [
                    ParsedRequest,
                    Configuration,
                    InitialStateFields[Parameters, Payloads, Record],
                    Mapping[str, bytes],
                ],
                NeuronResetEvent | None,
            ],
            _FreshStateReader[Configuration, Record],
            _InitialJoinReader[Parameters, Payloads, Record],
            _ParameterAuthorityReader[Configuration, Parameters],
        ],
        refusal: Callable[[str], Exception],
    ) -> tuple[InitialStateFields[Parameters, Payloads, Record], int]:
        """Join the same native readers to the captured request/state once."""

        request, configuration = request_context
        directory, payloads = context
        historical_event, require_fresh, require_initial_join, producer_parameters = readers
        return cls(
            lambda: historical_event(request, configuration, state, payloads),
            lambda: require_fresh(configuration, state.records, verb=request.verb),
            lambda: require_initial_join(request, state, verb=request.verb),
            lambda update_count, event: producer_parameters(
                request,
                directory,
                configuration,
                state.parameters,
                state_lineage=StateLineage(update_count, event),
            ),
        ).authenticate(request, state, refusal)


class _FreshStateReader[Configuration, Record](Protocol):
    def __call__(
        self, configuration: Configuration, records: tuple[Record, ...], *, verb: str
    ) -> None: ...


class _InitialJoinReader[Parameters, Payloads, Record](Protocol):
    def __call__(
        self,
        request: ParsedRequest,
        state: InitialStateFields[Parameters, Payloads, Record],
        *,
        verb: str,
    ) -> None: ...


class _ParameterAuthorityReader[Configuration, Parameters](Protocol):
    def __call__(
        self,
        request: ParsedRequest,
        directory: Path,
        configuration: Configuration,
        parameters: Parameters,
        *,
        state_lineage: StateLineage | None = None,
    ) -> Parameters: ...


def authenticated_training_state[
    Parameters: _ParameterIdentities,
    Payloads,
    Record: _NamedPayload,
](
    request: ParsedRequest,
    state: InitialStateFields[Parameters, Payloads, Record],
    readers: TrainingStateReaders[Parameters],
    refusal: Callable[[str], Exception],
) -> tuple[InitialStateFields[Parameters, Payloads, Record], int]:
    """Join retained lineage and adopt only the authenticated parameter field, or retain state."""

    event = readers.historical_event()
    count = training_update_count(state.records, request.verb, refusal)
    if not any(item.name == "parameter_state_report" for item in request.inputs):
        if count != 0 or event is not None:
            raise refusal("later training state requires parameter_state_report")
        readers.require_fresh()
        readers.require_initial_join()
        return state, count
    parameters = readers.producer_parameters(count, event)
    if (
        parameters.parameter_generation_id != state.descriptor.parameter_generation_id
        or parameters.parameter_generation_id == state.initialization.parameter_generation_id
    ):
        raise refusal("producer generation differs from the later optimizer state")
    return replace(state, parameters=parameters), count
