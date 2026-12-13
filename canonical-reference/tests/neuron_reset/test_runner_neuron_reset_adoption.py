"""Atomic runner adoption proofs for complete neuron reset candidates."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import cast

import pytest

from kamerton_canonical.data_type import FloatTensor
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.neuron_reset.neuron_reset import (
    NeuronResetRequest,
    NeuronResetResult,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_event import NeuronResetEvent
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
)
from kamerton_canonical.optimizer.update.core import OptimizerState
from kamerton_canonical.runner.optimizer_composition import optimizer_composition as composition
from kamerton_canonical.runner.optimizer_composition.neuron_reset_adoption import (
    NeuronResetAdoptionPorts,
    NeuronResetCandidateAdopterPort,
    NeuronResetDiagnosticsValidatorPort,
    validate_and_adopt_neuron_reset_candidate,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_reset_material import (
    OptimizerResetAuthority,
)


def _candidate() -> NeuronResetResult:
    parameters: Mapping[str, FloatTensor] = MappingProxyType({})
    return NeuronResetResult(
        parameter_registry=parameters,
        optimizer_state=cast(OptimizerState, object()),
        neuron_reset_generation_ledger=cast(NeuronResetGenerationLedger, object()),
        neuron_reset_generation_ledger_payload=b"ledger",
        neuron_reset_generation_ledger_sha256="0" * 64,
        event=cast(NeuronResetEvent, object()),
        event_payload=b"event",
        event_sha256="1" * 64,
    )


@dataclass
class _RecordingValidator:
    events: list[tuple[str, NeuronResetResult]]
    returned_value: object | None = None
    error: Exception | None = None

    def validate_neuron_reset_candidate(self, candidate: NeuronResetResult) -> None:
        self.events.append(("validate", candidate))
        if self.error is not None:
            raise self.error
        return cast(None, self.returned_value)


@dataclass
class _RecordingAdopter:
    events: list[tuple[str, NeuronResetResult]]
    returned_value: object | None = None
    error: Exception | None = None

    def adopt_neuron_reset_candidate(self, candidate: NeuronResetResult) -> None:
        self.events.append(("adopt", candidate))
        if self.error is not None:
            raise self.error
        return cast(None, self.returned_value)


@dataclass(frozen=True, slots=True, kw_only=True)
class _ForeignAdoptionPorts:
    diagnostics_validator: NeuronResetDiagnosticsValidatorPort
    candidate_adopter: NeuronResetCandidateAdopterPort


@dataclass
class _Invocation:
    monkeypatch: pytest.MonkeyPatch
    candidate: NeuronResetResult
    events: list[tuple[str, NeuronResetResult]] = field(default_factory=list)

    def install_core(self) -> None:
        def _reset_neurons(**_arguments: object) -> NeuronResetResult:
            self.events.append(("core", self.candidate))
            return self.candidate

        self.monkeypatch.setattr(composition, "reset_neurons", _reset_neurons)

    def call(self, ports: NeuronResetAdoptionPorts) -> NeuronResetResult:
        return composition.reset_neurons_and_adopt(
            authority=OptimizerResetAuthority(
                configuration_payload=b"configuration",
                configuration_byte_count=len(b"configuration"),
                configuration_digest="2" * 64,
                initialization_record_payload=b"initialization",
                initialization_record_byte_count=len(b"initialization"),
                initialization_record_digest="0" * 64,
            ),
            current=cast(tuple[Mapping[str, FloatTensor], OptimizerState], object()),
            request=cast(NeuronResetRequest, object()),
            adoption_ports=ports,
        )


def _ports(validator: _RecordingValidator, adopter: _RecordingAdopter) -> NeuronResetAdoptionPorts:
    return NeuronResetAdoptionPorts(
        diagnostics_validator=validator,
        candidate_adopter=adopter,
    )


class WhenANeuronResetCandidateIsAdopted:
    def should_validate_then_adopt_the_same_candidate_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one complete candidate and recording consumer-owned ports
        invocation = _Invocation(monkeypatch, _candidate())
        invocation.install_core()
        validator = _RecordingValidator(invocation.events)
        adopter = _RecordingAdopter(invocation.events)

        # When: the runner performs the complete adoption operation
        result = invocation.call(_ports(validator, adopter))

        # Then: construction, validation, and adoption are ordered and identity-preserving
        assert [event for event, _ in invocation.events] == ["core", "validate", "adopt"]
        assert all(candidate is invocation.candidate for _, candidate in invocation.events)
        assert result is invocation.candidate

    @pytest.mark.parametrize(
        "returned_value",
        (
            pytest.param(False, id="False"),
            pytest.param(0, id="0"),
            pytest.param("accepted", id="accepted"),
        ),
    )
    def should_refuse_a_non_none_diagnostics_result_without_adoption(
        self, monkeypatch: pytest.MonkeyPatch, returned_value: object
    ) -> None:
        # Given: diagnostics violates its exact-None success contract
        invocation = _Invocation(monkeypatch, _candidate())
        invocation.install_core()
        validator = _RecordingValidator(invocation.events, returned_value=returned_value)
        adopter = _RecordingAdopter(invocation.events)

        # When: the runner validates the candidate
        # Then: it refuses before exposing that candidate to adoption
        with pytest.raises(CanonicalReferenceError, match="validator must return exact None"):
            invocation.call(_ports(validator, adopter))
        assert [event for event, _ in invocation.events] == ["core", "validate"]

    def should_propagate_diagnostics_failure_without_adoption(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: diagnostics rejects the complete candidate
        invocation = _Invocation(monkeypatch, _candidate())
        invocation.install_core()
        validator = _RecordingValidator(invocation.events, error=RuntimeError("invalid"))
        adopter = _RecordingAdopter(invocation.events)

        # When: the runner invokes the failing diagnostics validator
        # Then: the failure propagates without any adoption call
        with pytest.raises(RuntimeError, match="invalid"):
            invocation.call(_ports(validator, adopter))
        assert [event for event, _ in invocation.events] == ["core", "validate"]

    def should_require_exact_none_from_the_atomic_adopter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an adopter violates its exact-None completion contract
        invocation = _Invocation(monkeypatch, _candidate())
        invocation.install_core()
        validator = _RecordingValidator(invocation.events)
        adopter = _RecordingAdopter(invocation.events, returned_value="not-none")

        # When: the runner reaches adoption after successful validation
        # Then: it refuses the malformed adopter response
        with pytest.raises(CanonicalReferenceError, match="adopter must return exact None"):
            invocation.call(_ports(validator, adopter))
        assert [event for event, _ in invocation.events] == ["core", "validate", "adopt"]


class WhenNeuronResetAdoptionPortsArePresented:
    def should_refuse_an_incomplete_exact_record_before_core_work(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an exact aggregate allocated without either consumer port
        invocation = _Invocation(monkeypatch, _candidate())
        invocation.install_core()

        # When: current-field authentication inspects the incomplete exact record
        # Then: it refuses before candidate construction
        with pytest.raises(CanonicalReferenceError, match="complete NeuronResetAdoptionPorts"):
            invocation.call(object.__new__(NeuronResetAdoptionPorts))
        assert invocation.events == []

    def should_authenticate_the_exact_port_record_before_core_work(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a structurally identical but foreign aggregate type
        invocation = _Invocation(monkeypatch, _candidate())
        invocation.install_core()
        validator = _RecordingValidator(invocation.events)
        adopter = _RecordingAdopter(invocation.events)
        foreign_ports = _ForeignAdoptionPorts(
            diagnostics_validator=validator,
            candidate_adopter=adopter,
        )

        # When: the runner authenticates the aggregate boundary
        # Then: the foreign record is rejected before candidate construction
        with pytest.raises(CanonicalReferenceError, match="exact NeuronResetAdoptionPorts"):
            invocation.call(cast(NeuronResetAdoptionPorts, foreign_ports))
        assert invocation.events == []

    @pytest.mark.parametrize(
        "foreign_member",
        (
            pytest.param(object(), id="foreign_member0"),
            pytest.param(1, id="1"),
            pytest.param("port", id="port"),
        ),
    )
    def should_authenticate_both_named_consumer_ports_before_core_work(
        self, monkeypatch: pytest.MonkeyPatch, foreign_member: object
    ) -> None:
        # Given: one member does not implement its verb-precise port
        invocation = _Invocation(monkeypatch, _candidate())
        invocation.install_core()
        validator = _RecordingValidator(invocation.events)
        ports = NeuronResetAdoptionPorts(
            diagnostics_validator=validator,
            candidate_adopter=cast(NeuronResetCandidateAdopterPort, foreign_member),
        )

        # When: the runner authenticates both named consumer authorities
        # Then: it refuses the foreign member before candidate construction
        with pytest.raises(CanonicalReferenceError, match="candidate_adopter"):
            invocation.call(ports)
        assert invocation.events == []

    def should_forbid_positional_port_construction(self) -> None:
        # Given: valid implementations of both named ports
        events: list[tuple[str, NeuronResetResult]] = []
        validator = _RecordingValidator(events)
        adopter = _RecordingAdopter(events)

        # When: positional construction attempts to transpose same-shaped authorities
        # Then: the keyword-only support record refuses the call
        with pytest.raises(TypeError):
            NeuronResetAdoptionPorts(  # type: ignore[call-arg]  # negative control: runtime kw-only refusal probe
                cast(NeuronResetDiagnosticsValidatorPort, validator),
                cast(NeuronResetCandidateAdopterPort, adopter),
            )


class WhenANeuronResetCandidateRecordIsIncomplete:
    def should_refuse_before_exposing_it_to_diagnostics_or_adoption(self) -> None:
        # Given: valid consumer ports but an exact candidate allocated without any fields
        events: list[tuple[str, NeuronResetResult]] = []
        ports = _ports(_RecordingValidator(events), _RecordingAdopter(events))

        # When: validation receives the incomplete exact candidate
        # Then: completeness is refused before either external call
        with pytest.raises(CanonicalReferenceError, match="complete NeuronResetResult"):
            validate_and_adopt_neuron_reset_candidate(object.__new__(NeuronResetResult), ports)
        assert events == []
