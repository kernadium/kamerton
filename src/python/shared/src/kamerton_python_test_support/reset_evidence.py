"""Retained reset-test assertions; these do not admit engine execution or create evidence."""

from collections.abc import Callable
from typing import ClassVar, Protocol

from kamerton_python_shared.diagnostics.raw.reset_records import (
    CompletedResetValidation,
    CompletedResetValidationRequest,
)
from kamerton_python_shared.optimizer.state.publication import ResetResultFields

from .reset_snapshots import CompletedResetFixture, DataclassResetRequest


def repeat_reset[Result](execute: Callable[[], Result]) -> tuple[Result, ...]:
    return tuple(execute() for _ in range(2))


def repeat_reset_invocation[Configuration, Source, Current, Request, Ports, Result](
    execute: Callable[[Configuration, Source, Current, Request, Ports], Result],
    inputs: tuple[Configuration, Source, Current, Request],
    ports: Callable[[], Ports],
) -> tuple[Result, ...]:
    """Retry one native operation with unchanged authority and independently built test ports."""

    return repeat_reset(lambda: execute(*inputs, ports()))


class _ResetPortsFactory[Initialization, Provider, Operations, Ports](Protocol):
    def __call__(
        self,
        *,
        initialization_record: Initialization,
        reset_material_provider: Provider,
        device_operations: Operations,
    ) -> Ports: ...


def reset_test_ports[Configuration, Initialization, Provider, Operations, Ports](
    configuration: Configuration,
    initialization: Callable[[Configuration], Initialization],
    material: Callable[[Configuration], Provider],
    operations: Callable[[], Operations],
    construct: _ResetPortsFactory[Initialization, Provider, Operations, Ports],
) -> Ports:
    """Project existing fixture members in their original order to the native port constructor."""

    return construct(
        initialization_record=initialization(configuration),
        reset_material_provider=material(configuration),
        device_operations=operations(),
    )


class _StorageIdentity(Protocol):
    @property
    def storage_identity(self) -> object: ...


class _StoredView(Protocol):
    @property
    def descriptor(self) -> _StorageIdentity: ...


class _Binding(Protocol):
    @property
    def tensor_view(self) -> _StoredView: ...


class _StorageParameters(Protocol):
    @property
    def bindings(self) -> tuple[_Binding, ...]: ...


def parameter_storage_identities(parameters: _StorageParameters) -> set[object]:
    return {binding.tensor_view.descriptor.storage_identity for binding in parameters.bindings}


class _ResetParameterGeneration(Protocol):
    @property
    def parameter_generation_id(self) -> str: ...


def assert_repeatable_reset[Parameters: _ResetParameterGeneration, StateLedger, Identity](
    results: tuple[ResetResultFields[Parameters, StateLedger], ...],
    storage_identities: Callable[[Parameters], set[Identity]],
) -> None:
    assert results[0].parameters.parameter_generation_id == (
        results[1].parameters.parameter_generation_id
    )
    assert results[0].event_payload == results[1].event_payload
    assert results[0].neuron_reset_generation_ledger_payload == (
        results[1].neuron_reset_generation_ledger_payload
    )
    assert storage_identities(results[0].parameters) != storage_identities(results[1].parameters)


def repeat_completed_reset_validation[Request: DataclassResetRequest](
    fixture: CompletedResetFixture[Request],
    validate: Callable[[Request], CompletedResetValidation],
) -> CompletedResetValidation:
    request = fixture.request
    event = fixture.after.last_reset_event
    first = validate(request)
    second = validate(request)
    assert first == second
    assert event is not None
    assert first.reset_event_sha256 == event.payload_sha256
    return first


def assert_completed_reset_receipt(
    actual: CompletedResetValidation,
    pre_parameter_generation_id: str,
    post_parameter_generation_id: str,
    validated_selection_count: int,
) -> None:
    """Check the original three fixture receipt fields, with no tolerance or numerical verdict."""

    assert actual.pre_parameter_generation_id == pre_parameter_generation_id
    assert actual.post_parameter_generation_id == post_parameter_generation_id
    assert actual.validated_selection_count == validated_selection_count


class RepeatableCompletedResetControls[
    Request: DataclassResetRequest = CompletedResetValidationRequest
]:
    """One inherited control over each engine's own fixture and diagnostic operation."""

    @staticmethod
    def _completed_reset_fixture() -> CompletedResetFixture[Request]:
        raise NotImplementedError("each native control supplies its own reset fixture")

    @staticmethod
    def _completed_reset_validator(request: Request) -> CompletedResetValidation:
        raise NotImplementedError("each native control supplies its own reset validator")

    _expected_reset_receipt: ClassVar[tuple[str, str, int]]

    def should_publish_repeatable_receipts_when_every_postcondition_matches(self) -> None:
        # Given: the native engine's complete immutable PRE/POST snapshots and replay.
        fixture = type(self)._completed_reset_fixture()
        # When: its own diagnostic validates the same read-only authorities twice.
        first = repeat_completed_reset_validation(fixture, type(self)._completed_reset_validator)
        # Then: neither authority was consumed and the receipt binds the exact transition.
        assert_completed_reset_receipt(first, *self._expected_reset_receipt)
