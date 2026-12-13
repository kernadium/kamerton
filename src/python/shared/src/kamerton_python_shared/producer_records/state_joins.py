"""Checking-only producer state joins; file/reset admission and generation adoption stay native."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

from kamerton_canonical.optimizer.neuron_reset.neuron_reset_event import NeuronResetEvent
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)
from kamerton_canonical.runner.protocol.update_records import STATE_ROLES, UpdateAuthority
from kamerton_python_shared.producer_records.reader import ProducerRecordReader
from kamerton_python_shared.runner.record_projection import _ParameterIdentity, content_identity


@dataclass(frozen=True, slots=True)
class StateLineage:
    """Captured state-only facts; no nominal dispatch, persisted type or live-state authority."""

    update_count: int
    reset_event: NeuronResetEvent | None


@dataclass(frozen=True, slots=True)
class StateProducerContext:
    update_count: int | None
    parameter_fingerprint: Callable[[], str]


@dataclass(frozen=True, slots=True)
class ResetProducerFormats:
    inputs: Mapping[str, tuple[str, str]]
    outputs: Mapping[str, tuple[str, str]]
    protocol_contract: str


@dataclass(frozen=True, slots=True)
class ParameterProducerReaders[Parameters]:
    """Native file admission/reset authentication and native metadata adoption."""

    read_report: Callable[[RequestArtifactReference], bytes]
    reset_event: Callable[[dict[str, Any], dict[str, RequestArtifactReference]], NeuronResetEvent]
    adopt_generation: Callable[[str], Parameters]


@dataclass(frozen=True, slots=True)
class ResetProducerContext:
    lineage: StateLineage | None
    formats: ResetProducerFormats
    read_event: Callable[[RequestArtifactReference], bytes]
    authenticate_event: Callable[[RequestArtifactReference, bytes], NeuronResetEvent]


class StateProducerReader:
    """Join authenticated report DTOs; native callers construct and adopt their own values."""

    def __init__(self, records: ProducerRecordReader) -> None:
        self._records = records

    def parameters_from_directory[Configuration, Parameters: _ParameterIdentity](
        self,
        context: tuple[ParsedRequest, Path, Configuration, StateLineage | None],
        current: Parameters,
        formats: ResetProducerFormats,
        readers: tuple[
            Callable[[RequestArtifactReference, Path, tuple[str, str]], bytes],
            _ResetAuthenticator[Configuration],
            Callable[[str], Parameters],
        ],
    ) -> Parameters:
        """Bind actual native file/event readers to the retained report and directory once."""

        request, directory, configuration, lineage = context
        read_artifact, authenticate_event, adopt_generation = readers
        return self.parameters_from_artifacts(
            request,
            lineage,
            current,
            formats,
            (
                lambda reference: read_artifact(
                    reference, directory, (formats.protocol_contract, "application/json")
                ),
                lambda reference, payload: authenticate_event(
                    configuration, reference, payload, expected_seed=None
                ),
                adopt_generation,
            ),
        )

    def parameters_from_artifacts[Parameters: _ParameterIdentity](
        self,
        request: ParsedRequest,
        lineage: StateLineage | None,
        current: Parameters,
        formats: ResetProducerFormats,
        readers: tuple[
            Callable[[RequestArtifactReference], bytes],
            Callable[[RequestArtifactReference, bytes], NeuronResetEvent],
            Callable[[str], Parameters],
        ],
    ) -> Parameters:
        """Join one captured parameter lineage using native file/event/adoption readers."""

        read_payload, authenticate_event, adopt_generation = readers
        return self.parameters_for_lineage(
            request,
            lineage,
            current,
            ParameterProducerReaders(
                read_payload,
                lambda report, references: self.reset_event_for_lineage(
                    report, references, lineage, formats, (read_payload, authenticate_event)
                ),
                adopt_generation,
            ),
        )

    def parameters_for_lineage[Parameters: _ParameterIdentity](
        self,
        request: ParsedRequest,
        lineage: StateLineage | None,
        current: Parameters,
        readers: ParameterProducerReaders[Parameters],
    ) -> Parameters:
        """Bind retained lineage and lazy current fingerprint to the sole report join."""

        state_count = None if lineage is None else lineage.update_count
        return self.parameters(
            request,
            StateProducerContext(state_count, lambda: current.parameter_fingerprint),
            readers,
        )

    def reset_event_for_lineage(
        self,
        report: dict[str, Any],
        references: dict[str, RequestArtifactReference],
        lineage: StateLineage | None,
        formats: ResetProducerFormats,
        readers: tuple[
            Callable[[RequestArtifactReference], bytes],
            Callable[[RequestArtifactReference, bytes], NeuronResetEvent],
        ],
    ) -> NeuronResetEvent:
        """Bind native file/event readers without repeating retained reset-context assembly."""

        read_event, authenticate_event = readers
        return self.reset_event(
            report,
            references,
            ResetProducerContext(lineage, formats, read_event, authenticate_event),
        )

    def parameters[Parameters: _ParameterIdentity](
        self,
        request: ParsedRequest,
        context: StateProducerContext,
        readers: ParameterProducerReaders[Parameters],
    ) -> Parameters:
        """Join retained report bytes before the original native generation-adoption callback."""

        references = {item.name: item for item in request.inputs}
        report = self._records.producer_document(
            readers.read_report(references["parameter_state_report"])
        )
        snapshots = self._records.producer_snapshots(report)
        self.require_success(report)
        if report["verb"] == "reset-neurons":
            if "last_reset_event" not in references:
                raise self._records.refusal(
                    "usage_or_configuration_error", 2, "reset producer requires last_reset_event"
                )
            event = readers.reset_event(report, references)
            return readers.adopt_generation(event.post_parameter_generation_id)
        authority = self.update(report, references, context)
        adopted = readers.adopt_generation(authority.after_generation)
        self._records.require_snapshot_fingerprints(
            snapshots, adopted.parameter_generation_id, adopted.parameter_fingerprint
        )
        return adopted

    def reset_event(
        self,
        report: dict[str, Any],
        references: dict[str, RequestArtifactReference],
        context: ResetProducerContext,
    ) -> NeuronResetEvent:
        """Join actual supplied event/producer/initialization records, never replay a reset."""

        lineage = context.lineage
        state_count = None if lineage is None else lineage.update_count
        event = None if lineage is None else lineage.reset_event
        sources, outputs = self.reset_sources(report, references, state_count, context.formats)
        reference = references["last_reset_event"]
        if event is None:
            payload = context.read_event(reference)
            event = context.authenticate_event(reference, payload)
        self._records.require_reset_producer_event_join(report, sources, outputs, event)
        self.require_reset_initialization(sources, references, state_count)
        return event

    def require_success(self, report: dict[str, Any]) -> None:
        if (
            report["status"] != "success"
            or report["exit_code"] != 0
            or any(report[name] is not None for name in ("error", "refusal", "capabilities"))
        ):
            raise self._records.refusal(
                "io_or_format_error", 4, "parameter_state_report must be a successful producer"
            )

    def update(
        self,
        report: dict[str, Any],
        references: dict[str, RequestArtifactReference],
        context: StateProducerContext,
    ) -> UpdateAuthority:
        state_count = context.update_count
        if report["verb"] not in ("apply-optimizer", "train-step", "train"):
            raise self._records.refusal(
                "usage_or_configuration_error",
                2,
                "parameter_state_report is not an optimizer-update producer",
            )
        if state_count is None and "last_reset_event" in references:
            raise self._records.refusal(
                "usage_or_configuration_error",
                2,
                "non-reset graph producer cannot consume last_reset_event",
            )
        authority = self._records.update_authority(report)
        self._records.match_state_outputs(
            authority.outputs, references, ("parameters",) if state_count is None else STATE_ROLES
        )
        if authority.after_generation == context.parameter_fingerprint():
            raise self._records.refusal(
                "usage_or_configuration_error",
                2,
                "later transaction generation cannot be a graph-only fingerprint",
            )
        if state_count is not None:
            source = {item.name: item for item in authority.inputs}
            if ("last_reset_event" in source) != ("last_reset_event" in references) or (
                "last_reset_event" in references
                and content_identity(source["last_reset_event"])
                != content_identity(references["last_reset_event"])
            ):
                raise self._records.refusal(
                    "usage_or_configuration_error",
                    2,
                    "producer historical reset event differs from current state",
                )
            if authority.after_count != state_count or content_identity(
                source["initialization_record"]
            ) != content_identity(references["initialization_record"]):
                raise self._records.refusal(
                    "usage_or_configuration_error",
                    2,
                    "producer counter or initialization lineage differs from current state",
                )
        return authority

    def reset_sources(
        self,
        report: dict[str, Any],
        references: dict[str, RequestArtifactReference],
        state_count: int | None,
        formats: ResetProducerFormats,
    ) -> tuple[dict[str, RequestArtifactReference], dict[str, RequestArtifactReference]]:
        sources, outputs = self._records.reset_producer_records(
            report, formats.inputs, formats.outputs, formats.protocol_contract
        )
        self._records.match_state_outputs(
            tuple(outputs.values()),
            references,
            ("parameters",) if state_count is None else STATE_ROLES,
        )
        if content_identity(
            replace(outputs["neuron_reset_event"], name="last_reset_event")
        ) != content_identity(references["last_reset_event"]):
            raise self._records.refusal(
                "usage_or_configuration_error",
                2,
                "reset producer event differs from supplied last_reset_event",
            )
        return sources, outputs

    def require_reset_initialization(
        self,
        sources: dict[str, RequestArtifactReference],
        references: dict[str, RequestArtifactReference],
        state_count: int | None,
    ) -> None:
        if state_count is not None and content_identity(
            sources["initialization_record"]
        ) != content_identity(references["initialization_record"]):
            raise self._records.refusal(
                "usage_or_configuration_error",
                2,
                "reset producer initialization lineage differs from current state",
            )


@dataclass(frozen=True, slots=True)
class ParameterAuthorityAdapter[Configuration, Parameters: _ParameterIdentity]:
    """Bind directory-scoped producer, reset, and generation adapters once per runner."""

    reader: StateProducerReader
    formats: ResetProducerFormats
    read_artifact: Callable[[RequestArtifactReference, Path, tuple[str, str]], bytes]
    authenticate_reset: _ResetAuthenticator[Configuration]
    replace_generation: Callable[[Parameters, str], Parameters]

    def __call__(
        self,
        request: ParsedRequest,
        directory: Path,
        configuration: Configuration,
        parameters: Parameters,
        *,
        state_lineage: StateLineage | None = None,
    ) -> Parameters:
        return self.reader.parameters_from_directory(
            (request, directory, configuration, state_lineage),
            parameters,
            self.formats,
            (
                self.read_artifact,
                self.authenticate_reset,
                lambda generation: self.replace_generation(parameters, generation),
            ),
        )


class _ResetAuthenticator[Configuration](Protocol):
    def __call__(
        self,
        configuration: Configuration,
        reference: RequestArtifactReference,
        payload: bytes,
        *,
        expected_seed: str | None,
    ) -> NeuronResetEvent: ...
