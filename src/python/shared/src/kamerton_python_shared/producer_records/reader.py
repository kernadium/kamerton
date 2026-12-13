"""Shared checking-only producer-record reader; engines retain typed refusal construction."""

import hashlib
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from kamerton_canonical.configuration import ModelConfiguration
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_event import (
    NeuronResetEvent,
    decode_neuron_reset_event,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
)
from kamerton_canonical.optimizer.ports import OptimizerError
from kamerton_canonical.runner.protocol import producer_records as _producer_records
from kamerton_canonical.runner.protocol import update_records as _records
from kamerton_canonical.runner.protocol.initialization_record import InitializationRecord
from kamerton_canonical.runner.protocol.record_errors import RecordAdmissionError
from kamerton_canonical.runner.protocol.report_records import ReportExitCode, ReportStatus
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
    RequestedExecution,
)
from kamerton_canonical.runner.protocol.update_records import UpdateAuthority
from kamerton_python_shared.runner.record_projection import _ProducerFacts, content_identity


@dataclass(frozen=True, slots=True)
class CacheSnapshotContext:
    """Already captured facts and native read-only projection callbacks, not file authority."""

    facts: _ProducerFacts
    resolved_execution: Callable[[ParsedRequest], RequestedExecution]
    payload_inventory: Callable[[RequestArtifactReference], dict[str, object]]

    @classmethod
    def from_material(
        cls,
        material: tuple[_ProducerFacts, bytes],
        readers: tuple[
            Callable[[ParsedRequest], RequestedExecution],
            Callable[[RequestArtifactReference, bytes], dict[str, object]],
        ],
    ) -> CacheSnapshotContext:
        """Bind actual retained cache bytes to its inventory reader without replaying a cache."""

        facts, payload = material
        resolved_execution, payload_inventory = readers
        return cls(
            facts, resolved_execution, lambda reference: payload_inventory(reference, payload)
        )


class _ProducerRefusalBoundary:
    """Translate only the existing wire admission error through the native refusal factory."""

    def __init__(
        self, error_type: Callable[[ReportStatus, ReportExitCode, str], Exception]
    ) -> None:
        self._error_type = error_type

    def refusal(self, status: ReportStatus, exit_code: ReportExitCode, message: str) -> Exception:
        """Construct the native refusal without weakening or translating its category."""

        return self._error_type(status, exit_code, message)

    @contextmanager
    def _refusal_boundary(self) -> Iterator[None]:
        try:
            yield
        except RecordAdmissionError as error:
            raise self._error_type(error.status, error.exit_code, str(error)) from error

    def producer_object(self, value: object, names: set[str]) -> dict[str, Any]:
        with self._refusal_boundary():
            return _records.producer_object(value, names)

    def require_digest(self, value: object) -> str:
        with self._refusal_boundary():
            return _records.require_digest(value)


class _ResetProducerReader(_ProducerRefusalBoundary):
    """Retained reset event, producer and ledger joins under one native refusal binding."""

    def require_reset_ledger(
        self,
        event: NeuronResetEvent,
        identity: tuple[InitializationRecord, str, dict[str, RequestArtifactReference]],
        predecessor: tuple[
            NeuronResetGenerationLedger,
            Callable[[NeuronResetGenerationLedger], bytes],
        ],
    ) -> None:
        """Perform the existing identity join before the retained predecessor check."""

        self.require_reset_ledger_identity(event, *identity)
        self.require_reset_ledger_predecessor(event, *predecessor)

    def decode_reset_event(
        self,
        model: ModelConfiguration,
        reference: RequestArtifactReference,
        payload: bytes,
        expected_seed: str | None,
    ) -> NeuronResetEvent:
        """Decode captured event bytes within the original closed codec-error boundary."""

        try:
            return decode_neuron_reset_event(
                model,
                payload,
                parameter_seed_identity=expected_seed,
                expected_byte_count=int(reference.byte_count),
                expected_sha256=reference.sha256,
            )
        except (CanonicalReferenceError, OptimizerError) as error:
            raise self.refusal("io_or_format_error", 4, str(error)) from error

    def require_reset_event_generation(
        self,
        event: NeuronResetEvent,
        derive_generation: Callable[[NeuronResetEvent], str],
        mismatch_message: str,
    ) -> None:
        """Keep the native domain-derived generation and original non-advancement check."""

        if event.post_parameter_generation_id != derive_generation(event) or (
            event.post_parameter_generation_id == event.pre_parameter_generation_id
        ):
            raise self.refusal("usage_or_configuration_error", 2, mismatch_message)

    def require_reset_ledger_identity(
        self,
        event: NeuronResetEvent,
        initialization: InitializationRecord,
        optimizer_variant: str,
        references: dict[str, RequestArtifactReference],
    ) -> None:
        """Join historical event identities; native callers still encode/admit their ledger."""

        if (
            event.initialization_event_identity_sha256 != references["initialization_record"].sha256
            or event.parameter_seed != initialization.parameter_seed
            or event.optimizer_variant != optimizer_variant
            or event.post_neuron_reset_generation_ledger_sha256
            != references["neuron_reset_ledger"].sha256
        ):
            raise self.refusal(
                "usage_or_configuration_error",
                2,
                "reset event initialization, optimizer or post-ledger identity differs",
            )

    def reset_producer_records(
        self,
        report: dict[str, Any],
        input_formats: Mapping[str, tuple[str, str]],
        output_formats: Mapping[str, tuple[str, str]],
        protocol_contract: str,
    ) -> tuple[dict[str, RequestArtifactReference], dict[str, RequestArtifactReference]]:
        """Check retained wire roles using the caller's exact native route formats."""

        with self._refusal_boundary():
            provenance = report["provenance"]
            if (
                provenance["update_evidence"] is not None
                or provenance["selftest"] is not None
                or provenance["snapshots"]
                or provenance["train_steps"]
            ):
                raise RecordAdmissionError(
                    "usage_or_configuration_error",
                    2,
                    "reset producer cannot carry update, snapshot, train or selftest evidence",
                )
            _records.require_digest(provenance["source_state_configuration_sha256"])
            sources = {item["name"]: RequestArtifactReference(**item) for item in report["inputs"]}
            outputs = {item["name"]: RequestArtifactReference(**item) for item in report["outputs"]}
            if set(sources) - {"last_reset_event", "parameter_state_report"} != set(
                input_formats
            ) or set(outputs) != set(output_formats):
                raise RecordAdmissionError(
                    "io_or_format_error", 4, "reset producer artifact roles differ"
                )
            for name, reference in (*sources.items(), *outputs.items()):
                formats = output_formats if name in outputs else input_formats
                if (reference.contract_id, reference.media_type) != formats.get(
                    name, (protocol_contract, "application/json")
                ):
                    raise RecordAdmissionError(
                        "usage_or_configuration_error", 2, "reset producer artifact format differs"
                    )
            return sources, outputs

    def require_reset_producer_event_join(
        self,
        report: dict[str, Any],
        sources: dict[str, RequestArtifactReference],
        outputs: dict[str, RequestArtifactReference],
        event: NeuronResetEvent,
    ) -> None:
        """Compare authenticated event facts only; never load or authenticate native state."""

        if (
            event.action_identity_sha256 != report["request_sha256"]
            or event.initialization_event_identity_sha256 != sources["initialization_record"].sha256
            or event.pre_neuron_reset_generation_ledger_sha256
            != sources["neuron_reset_ledger"].sha256
            or event.post_neuron_reset_generation_ledger_sha256
            != outputs["next_neuron_reset_ledger"].sha256
        ):
            raise self._error_type(
                "usage_or_configuration_error",
                2,
                "reset producer event action, initialization or ledger binding differs",
            )

    def require_reset_ledger_predecessor(
        self,
        event: NeuronResetEvent,
        ledger: NeuronResetGenerationLedger,
        encode_predecessor: Callable[[NeuronResetGenerationLedger], bytes],
    ) -> None:
        """Check sparse retained history without executing a reset or adopting live state."""

        selected = {
            (item.block_number, item.intermediate_index): item.neuron_reset_generation
            for item in event.selected_slices
        }
        entries = {
            (item.block_number, item.intermediate_index): item
            for item in ledger.neuron_reset_generation_entries
        }
        if any(
            coordinate not in entries or entries[coordinate].neuron_reset_generation != generation
            for coordinate, generation in selected.items()
        ):
            raise self._error_type(
                "usage_or_configuration_error",
                2,
                "reset event selected generations differ from the current ledger",
            )
        prior_entries = []
        for coordinate, entry in entries.items():
            if coordinate in selected:
                if entry.neuron_reset_generation == 1:
                    continue
                prior_entries.append(
                    replace(entry, neuron_reset_generation=entry.neuron_reset_generation - 1)
                )
            else:
                prior_entries.append(entry)
        prior = replace(ledger, neuron_reset_generation_entries=tuple(prior_entries))
        prior_bytes = encode_predecessor(prior)
        if (
            hashlib.sha256(prior_bytes).hexdigest()
            != event.pre_neuron_reset_generation_ledger_sha256
        ):
            raise self._error_type(
                "usage_or_configuration_error",
                2,
                "reset event does not bind the exact ledger predecessor",
            )


class ProducerRecordReader(_ResetProducerReader):
    """Reuse the admitted wire reader without granting file, live-state or route authority."""

    def read_cache_producer(
        self,
        request: ParsedRequest,
        read_payload: Callable[[RequestArtifactReference], bytes],
    ) -> tuple[dict[str, Any], dict[str, RequestArtifactReference], dict[str, Any]]:
        """Read through native file admission before the sole retained cache-report join."""

        reference = next(item for item in request.inputs if item.name == "activation_cache_report")
        payload = read_payload(reference)
        return self.cache_producer_records(request, self.cache_producer_document(payload))

    def read_cache_producer_from_directory(
        self,
        request: ParsedRequest,
        directory: Path,
        read_artifact: Callable[[RequestArtifactReference, Path, tuple[str, str]], bytes],
        report_format: tuple[str, str],
    ) -> tuple[dict[str, Any], dict[str, RequestArtifactReference], dict[str, Any]]:
        """Keep file authority in the native reader while sharing its report-context binding."""

        return self.read_cache_producer(
            request, lambda reference: read_artifact(reference, directory, report_format)
        )

    def validate_provenance_shape(self, report: dict[str, Any]) -> None:
        with self._refusal_boundary():
            _records.validate_provenance_shape(report)

    def update_authority(self, report: dict[str, Any]) -> UpdateAuthority:
        with self._refusal_boundary():
            return _records.update_authority(report)

    def producer_document(self, payload: bytes) -> dict[str, Any]:
        with self._refusal_boundary():
            return _producer_records.producer_document(payload)

    def producer_snapshots(self, report: dict[str, Any]) -> list[dict[str, Any]]:
        with self._refusal_boundary():
            return _producer_records.producer_snapshots(report)

    def gradient_producer_inputs(
        self, request: ParsedRequest, report: dict[str, Any]
    ) -> dict[str, RequestArtifactReference]:
        with self._refusal_boundary():
            return _records.gradient_producer_inputs(request, report)

    def require_gradient_producer_roles(
        self,
        verb: str,
        inputs: dict[str, RequestArtifactReference],
        outputs: dict[str, RequestArtifactReference],
    ) -> None:
        with self._refusal_boundary():
            _records.require_gradient_producer_roles(verb, inputs, outputs)

    def require_gradient_provenance(self, report: dict[str, Any], generation: str) -> None:
        with self._refusal_boundary():
            _records.require_gradient_provenance(report, generation)

    def cache_producer_document(self, payload: bytes) -> dict[str, Any]:
        with self._refusal_boundary():
            return _producer_records.cache_producer_document(payload)

    def cache_producer_records(
        self, request: ParsedRequest, document: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, RequestArtifactReference], dict[str, Any]]:
        with self._refusal_boundary():
            return _producer_records.cache_producer_records(request, document)

    def match_state_outputs(
        self,
        produced_references: tuple[RequestArtifactReference, ...],
        references: dict[str, RequestArtifactReference],
        roles: tuple[str, ...],
    ) -> None:
        with self._refusal_boundary():
            _producer_records.match_state_outputs(produced_references, references, roles)

    def require_snapshot_fingerprints(
        self, snapshots: list[dict[str, Any]], current_generation: str, current_fingerprint: str
    ) -> None:
        with self._refusal_boundary():
            _producer_records.require_snapshot_fingerprints(
                snapshots, current_generation, current_fingerprint
            )

    def require_cache_snapshot_join(
        self,
        snapshot: dict[str, Any],
        expected: dict[str, Any],
        report: dict[str, Any],
        execution: dict[str, Any],
    ) -> None:
        with self._refusal_boundary():
            _producer_records.require_cache_snapshot_join(snapshot, expected, report, execution)

    def require_cache_snapshot_projection(
        self,
        request: ParsedRequest,
        report: dict[str, Any],
        inputs: dict[str, RequestArtifactReference],
        snapshot: dict[str, Any],
        context: CacheSnapshotContext,
    ) -> None:
        """Reuse the exact retained cache projection before any native state adoption."""

        source = {item.name: item for item in request.inputs}
        execution = {
            "requested_execution": asdict(request.requested_execution),
            "resolved_execution": asdict(context.resolved_execution(request)),
        }
        facts = context.facts
        expected = _producer_records.cache_snapshot_projection(
            snapshot,
            _producer_records.CacheSnapshotProducerFields(
                consumed_versions=facts.consumed_versions,
                producer_identity=facts.producer,
            ),
            content_identity(inputs["input"]),
            execution,
            context.payload_inventory(source["activation_cache"]),
        )
        self.require_cache_snapshot_join(snapshot, expected, report, execution)


@dataclass(frozen=True, slots=True)
class CacheProducerReader:
    """Native file and projection bindings for the family's existing cache-report joins."""

    records: ProducerRecordReader
    artifact: tuple[
        Callable[[RequestArtifactReference, Path, tuple[str, str]], bytes], tuple[str, str]
    ]
    projections: tuple[
        Callable[[ParsedRequest], RequestedExecution],
        Callable[[RequestArtifactReference, bytes], dict[str, object]],
    ]

    def read(
        self, request: ParsedRequest, directory: Path
    ) -> tuple[dict[str, Any], dict[str, RequestArtifactReference], dict[str, Any]]:
        read_artifact, report_format = self.artifact
        return self.records.read_cache_producer_from_directory(
            request, directory, read_artifact, report_format
        )

    def require(
        self,
        request: ParsedRequest,
        report: dict[str, Any],
        inputs: dict[str, RequestArtifactReference],
        snapshot: dict[str, Any],
        material: tuple[_ProducerFacts, bytes],
    ) -> None:
        self.records.require_cache_snapshot_projection(
            request,
            report,
            inputs,
            snapshot,
            CacheSnapshotContext.from_material(material, self.projections),
        )
