"""Authenticated initial-state decoding with native record codecs, validators and refusals."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from kamerton_canonical.configuration import ConfigurationRecord
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_event import NeuronResetEvent
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import OptimizerStateArtifact
from kamerton_canonical.runner.protocol.initialization_record import InitializationRecord
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)
from kamerton_python_shared.optimizer.state.inventory import (
    _InitialPatternSpec,
    require_initial_storage_patterns,
)
from kamerton_python_shared.training import state_records as _records
from kamerton_python_shared.training.state_records import (
    InitialStateFields,
    StateMemberReaders,
    _NamedPayload,
    _PayloadConstructor,
)


@dataclass(frozen=True, slots=True)
class GraphInputReader[Configuration, Artifact, Record, Inputs]:
    read_artifact: Callable[[RequestArtifactReference, Path], bytes]
    source: Callable[[Configuration, RequestArtifactReference, bytes], Record]
    parameters: Callable[[Configuration, bytes, str], Artifact]
    parameter_authority: Callable[[ParsedRequest, Path, Configuration, Artifact], Artifact]
    construct: Callable[[bytes, Artifact, Record, Record | None], Inputs]
    configured_read: Callable[[Configuration, RequestArtifactReference, Path], bytes] | None = None

    def read(
        self,
        request: ParsedRequest,
        configuration: Configuration,
        directory: Path,
    ) -> Inputs:
        """Read ordinary graph bytes before source, target and parameter-authority admission."""

        references = {reference.name: reference for reference in request.inputs}
        payloads = {
            name: (
                self.read_artifact(reference, directory)
                if self.configured_read is None
                else self.configured_read(configuration, reference, directory)
            )
            for name, reference in references.items()
            if name not in ("parameter_state_report", "last_reset_event")
        }
        source = self.source(configuration, references["input"], payloads["input"])
        target = (
            self.source(configuration, references["target"], payloads["target"])
            if "target" in references
            else None
        )
        artifact = self.parameters(
            configuration,
            payloads["parameters"],
            references["parameters"].sha256,
        )
        if "parameter_state_report" in references:
            artifact = self.parameter_authority(request, directory, configuration, artifact)
        return self.construct(payloads["parameters"], artifact, source, target)


@dataclass(frozen=True, slots=True)
class StateRecordReader[Configuration, Record: _NamedPayload]:
    decode: Callable[[bytes, str], tuple[Record, ...]]
    binary32: Callable[[Record], bool]
    validate: Callable[[Configuration, tuple[Record, ...]], None]
    non_finite: Callable[[], Exception]
    format_error: tuple[type[Exception], Callable[[str], Exception]]
    configured_decode: Callable[[Configuration, bytes, str], tuple[Record, ...]] | None = None

    def read(self, configuration: Configuration, payload: bytes, digest: str) -> tuple[Record, ...]:
        records = (
            self.decode(payload, digest)
            if self.configured_decode is None
            else self.configured_decode(configuration, payload, digest)
        )
        _records.require_finite_binary32_records(records, self.binary32, self.non_finite)
        error_type, refusal = self.format_error
        try:
            self.validate(configuration, records)
        except error_type as error:
            raise refusal(str(error)) from error
        return records


@dataclass(frozen=True, slots=True)
class InitialStateReader[Configuration, Parameters, Payloads, Record]:
    """One artifact join, retaining each native parameter authentication and configuration seam."""

    parameters: Callable[[Configuration, bytes, str], Parameters]
    canonical: Callable[[Configuration], ConfigurationRecord]
    identity: Callable[[Configuration, OptimizerStateArtifact], None]
    records: Callable[[Configuration, bytes, str], tuple[Record, ...]]
    invalid: Callable[[str], Exception]
    format_error: Callable[[str], Exception]
    payloads: _PayloadConstructor[Payloads]

    def decode(
        self,
        request: ParsedRequest,
        configuration: Configuration,
        payloads: Mapping[str, bytes],
    ) -> InitialStateFields[Parameters, Payloads, Record]:
        references = {reference.name: reference for reference in request.inputs}
        parameters = self.parameters(
            configuration, payloads["parameters"], references["parameters"].sha256
        )
        try:
            canonical = self.canonical(configuration)
            members = _records.decode_state_members(
                canonical,
                references,
                payloads,
                StateMemberReaders(
                    lambda descriptor: self.identity(configuration, descriptor),
                    lambda payload, digest: self.records(configuration, payload, digest),
                    self.invalid,
                ),
            )
        except CanonicalReferenceError as error:
            raise self.format_error(str(error)) from error
        return _records.initial_state_fields(
            canonical, parameters, payloads, members, self.payloads
        )


type _LedgerCheck[Configuration] = Callable[
    [
        Configuration,
        NeuronResetEvent,
        NeuronResetGenerationLedger,
        InitializationRecord,
        dict[str, RequestArtifactReference],
    ],
    None,
]


@dataclass(frozen=True, slots=True)
class StateLineagePolicy[
    Configuration,
    Parameters: _records._ParameterIdentities,
    Payloads,
    Record: _NamedPayload,
    Spec: _InitialPatternSpec,
]:
    """Bind one engine's native lineage, inventory and refusal hooks across state verbs."""

    authenticate_reset_event: _records._ResetEventAuthenticator[Configuration]
    require_reset_ledger: _LedgerCheck[Configuration]
    parameter_authority: _records._ParameterAuthorityReader[Configuration, Parameters]
    inventory_specs: Callable[[Configuration], tuple[Spec, ...]]
    non_initial_state: Callable[[str], Exception]
    non_initial_join: Callable[[str], Exception]
    invalid: Callable[[str], Exception]

    def require_state_lineage(
        self,
        request: ParsedRequest,
        configuration: Configuration,
        state: InitialStateFields[Parameters, Payloads, Record],
        payloads: Mapping[str, bytes],
    ) -> NeuronResetEvent | None:
        readers = _records.HistoricalResetReaders.for_state(
            configuration, state, self.authenticate_reset_event, self.require_reset_ledger
        )
        return _records.historical_reset_event(request, state, payloads, readers, self.invalid)

    def require_fresh_state(
        self, configuration: Configuration, records: tuple[Record, ...], *, verb: str
    ) -> None:
        _records.require_fresh_state_storage(
            records,
            lambda: self.non_initial_state(verb),
            lambda: self.inventory_specs(configuration),
            partial(require_initial_storage_patterns, refusal=self.invalid),
        )

    def require_initial_joins(
        self,
        request: ParsedRequest,
        state: InitialStateFields[Parameters, Payloads, Record],
        *,
        verb: str,
    ) -> None:
        refusals = _records.InitialStateRefusals(lambda: self.non_initial_join(verb), self.invalid)
        _records.require_fresh_initial_join(request, state, refusals)

    def adopt_state(
        self,
        request: ParsedRequest,
        configuration: Configuration,
        directory: Path,
        state: InitialStateFields[Parameters, Payloads, Record],
        payloads: Mapping[str, bytes],
    ) -> tuple[InitialStateFields[Parameters, Payloads, Record], int]:
        callbacks = (
            self.require_state_lineage,
            self.require_fresh_state,
            self.require_initial_joins,
            self.parameter_authority,
        )
        return _records.TrainingStateReaders.adopt(
            (request, configuration), state, (directory, payloads), callbacks, self.invalid
        )
